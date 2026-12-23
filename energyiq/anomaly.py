"""Production anomaly detection: expected-output models, rule detectors, and scoring against known faults.

Approach (what a performance engineer would do):
1. Estimate what the plant SHOULD have produced each hour from the weather (expected output).
2. Compare with what the meter says, and flag patterns that faults leave behind:
   - outage: weather says the plant should produce, the meter says ~0
   - flat output: the reading does not change for hours (stuck sensor, or output held at a cap)
   - underperformance: a day's measured / expected ratio far below the plant's normal ratio
3. Merge flagged hours into events and, for the demo stations, score them against the injected faults.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SOLAR_FEATURES = ["ghi", "dni", "dhi", "temp_c", "zenith", "hour"]
WIND_FEATURES = ["wind_ms", "temp_c", "pressure_hpa", "hour"]


def _calendar(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["ts"].dt.hour
    out["doy"] = out["ts"].dt.dayofyear
    return out


def calibrated_physics(df: pd.DataFrame, rated_kw: float) -> tuple[pd.Series, float]:
    """Physics expectation scaled by the plant's typical measured/expected ratio (median, so faults barely move it)."""
    ok = (df["expected_kw"] > 0.2 * rated_kw) & (df["power_kw"] > 0.01 * rated_kw)
    k = float((df.loc[ok, "power_kw"] / df.loc[ok, "expected_kw"]).median()) if ok.sum() > 24 else 1.0
    return (df["expected_kw"] * k).rename("expected_cal_kw"), k


def learned_expected(df: pd.DataFrame, kind: str, folds: str = "month", use_physics: bool = False) -> pd.Series:
    """Gradient boosting from weather to output, predicted out-of-fold (each month by a model that never saw it),
    so a fault inside a month cannot be learned as normal. Median (absolute error) loss resists the faults
    left in the training months."""
    d = _calendar(df)
    feats = [f for f in (SOLAR_FEATURES if kind == "solar" else WIND_FEATURES) if f in d.columns]
    if use_physics and "expected_kw" in d.columns:
        feats = feats + ["expected_kw"]
    if not feats:
        raise ValueError("No weather columns to learn from.")
    groups = d["ts"].dt.month if folds == "month" else d["ts"].dt.isocalendar().week
    pred = np.zeros(len(d))
    for g in groups.unique():
        tr, te = groups != g, groups == g
        m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.1, random_state=0)
        m.fit(d.loc[tr, feats], d.loc[tr, "power_kw"])
        pred[te.to_numpy()] = m.predict(d.loc[te, feats])
    return pd.Series(np.clip(pred, 0, None), index=df.index, name="expected_hybrid_kw" if use_physics else "expected_ml_kw")


def compare_expected_models(df: pd.DataFrame, kind: str, rated_kw: float, truth: pd.DataFrame | None = None) -> pd.DataFrame:
    """MAE (% of rating) of each expected-output model on hours without a known fault and with daylight/wind."""
    models = candidate_models(df, kind, rated_kw)
    clean = pd.Series(True, index=df.index)
    if truth is not None:
        for _, e in truth.iterrows():
            clean.iloc[int(e["i0"]):int(e["i1"])] = False
    use = clean & (df["expected_kw"] > 0.02 * rated_kw)
    y = df.loc[use, "power_kw"]
    rows = []
    for name, p in models.items():
        err = (y - p[use]).abs()
        allh = df["expected_kw"] > 0.02 * rated_kw if "expected_kw" in df else df["power_kw"] >= 0
        rows.append({"model": name, "nmae_pct": 100 * err.mean() / rated_kw,
                     "bias_pct": 100 * (p[use] - y).mean() / rated_kw,
                     "median_abs_err_pct_all_hours": 100 * (df.loc[allh, "power_kw"] - p[allh]).abs().median() / rated_kw,
                     "hours": int(use.sum())})
    return pd.DataFrame(rows)


def candidate_models(df: pd.DataFrame, kind: str, rated_kw: float) -> dict[str, pd.Series]:
    out = {}
    if "expected_kw" in df.columns:
        out["physics, calibrated"] = calibrated_physics(df, rated_kw)[0]
    out["gradient boosting on weather"] = learned_expected(df, kind)
    if "expected_kw" in df.columns:
        out["hybrid: gradient boosting + physics"] = learned_expected(df, kind, use_physics=True)
    return out


def choose_expected(df: pd.DataFrame, kind: str, rated_kw: float) -> tuple[str, pd.Series, pd.DataFrame]:
    """Pick the expected-output model without using any fault labels: lowest median absolute error over all
    producing hours (the median ignores the few hours a fault distorts)."""
    models = candidate_models(df, kind, rated_kw)
    base = df["expected_kw"] if "expected_kw" in df.columns else df["power_kw"]
    hours = base > 0.02 * rated_kw
    score = {k: float((df.loc[hours, "power_kw"] - v[hours]).abs().median()) for k, v in models.items()}
    best = min(score, key=score.get)
    table = pd.DataFrame({"model": list(score), "median_abs_err_pct": [100 * v / rated_kw for v in score.values()]})
    return best, models[best], table


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (exclusive) of each run of True."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def detect(df: pd.DataFrame, expected: pd.Series, rated_kw: float, kind: str,
           min_outage_h: int = 2, min_flat_h: int = 4, z_thresh: float = 4.0, min_drop: float = 0.04) -> pd.DataFrame:
    """Return detected events: type, start, end, hours, energy gap (kWh), evidence."""
    p = df["power_kw"].to_numpy()
    e = expected.to_numpy()
    ts = df["ts"].reset_index(drop=True)
    events = []
    used = np.zeros(len(p), dtype=bool)

    # 1) outage
    outage = (e >= 0.10 * rated_kw) & (p <= 0.01 * rated_kw)
    for a, b in _runs(outage):
        if b - a >= min_outage_h:
            events.append(("outage", a, b, "expected output but the meter reads ~0"))
            used[a:b] = True

    # 2) flat output (identical consecutive readings while the plant is producing)
    same = np.concatenate([[False], np.abs(np.diff(p)) < 1e-6]) & (p > 0.01 * rated_kw)
    # a run of k identical diffs means k+1 identical readings
    for a, b in _runs(same):
        a0 = a - 1
        if b - a0 >= min_flat_h:
            val = p[a0]
            exp_mean = e[a0:b].mean()
            if val < 0.95 * rated_kw and exp_mean > 1.15 * val:
                events.append(("capped_output", a0, b, f"held at {val:,.0f} kW while {exp_mean:,.0f} kW was expected"))
            else:
                events.append(("stuck_reading", a0, b, f"reading frozen at {val:,.0f} kW"))
            used[a0:b] = True

    # 3) daily underperformance, robust z against the plant's own normal ratio
    d = pd.DataFrame({"day": ts.dt.normalize(), "p": p, "e": e, "ok": (e >= 0.10 * rated_kw) & ~used})
    if "temp_c" in df.columns:
        d["temp_c"] = df["temp_c"].to_numpy()
    g = d[d["ok"]].groupby("day")
    daily = pd.DataFrame({"p": g["p"].sum(), "e": g["e"].sum(), "n": g.size()})
    if "temp_c" in d.columns:
        daily["temp_c"] = g["temp_c"].mean()
    daily = daily[(daily["n"] >= 3) & (daily["e"] > 0.5 * rated_kw)]
    if len(daily) >= 20:
        r = daily["p"] / daily["e"]
        med = r.median()
        mad = 1.4826 * (r - med).abs().median()
        z = (r - med) / max(mad, 1e-3)
        bad = (z < -z_thresh) & (r < med - min_drop)
        daily["ratio"], daily["z"], daily["bad"] = r, z, bad
        days = daily.index.to_numpy()
        flags = bad.to_numpy()
        i = 0
        while i < len(days):
            if not flags[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(days) and flags[j + 1] and (days[j + 1] - days[j]) <= np.timedelta64(3, "D"):
                j += 1
            start, end = pd.Timestamp(days[i]), pd.Timestamp(days[j]) + pd.Timedelta(days=1)
            a = int(np.searchsorted(ts.to_numpy(), start.to_datetime64()))
            b = int(np.searchsorted(ts.to_numpy(), end.to_datetime64()))
            seg = daily.iloc[i:j + 1]
            typ = "underperformance"
            drop = 1 - seg["p"].sum() / seg["e"].sum()
            if kind == "wind" and "temp_c" in seg and seg["temp_c"].mean() < 1.0 and drop > 0.25:
                typ = "icing_suspected"
            ev = f"output {100 * (1 - seg['p'].sum() / seg['e'].sum()):.0f}% below expected over {j - i + 1} day(s)"
            events.append((typ, a, b, ev))
            i = j + 1

    # merge pieces of one outage split by night or calm hours
    events.sort(key=lambda x: x[1])
    merged = []
    for ev in events:
        if merged and ev[0] == merged[-1][0] == "outage" and ev[1] - merged[-1][2] <= 18:
            merged[-1] = ("outage", merged[-1][1], ev[2], merged[-1][3])
        else:
            merged.append(ev)
    events = merged
    rows = []
    for typ, a, b, ev in events:
        rows.append({"type": typ, "i0": int(a), "i1": int(b), "start": ts.iloc[a], "end": ts.iloc[b - 1] + pd.Timedelta(hours=1),
                     "hours": int(b - a), "energy_gap_kwh": float(np.clip(e[a:b] - p[a:b], 0, None).sum()), "evidence": ev})
    out = pd.DataFrame(rows, columns=["type", "i0", "i1", "start", "end", "hours", "energy_gap_kwh", "evidence"])
    return out.sort_values("i0").reset_index(drop=True)


def evaluate(detected: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Event-level scoring: a fault counts as found if any detected event overlaps it; a detection is correct
    if it overlaps any injected fault. Only faults with a visible effect (truth.detectable) count for recall."""
    def overlaps(a0, a1, b0, b1):
        return a0 < b1 and b0 < a1

    t = truth[truth["detectable"]] if "detectable" in truth else truth
    found, delays = [], []
    for _, f in t.iterrows():
        hits = [d for _, d in detected.iterrows() if overlaps(d["i0"], d["i1"], f["i0"], f["i1"])]
        found.append(bool(hits))
        if hits:
            delays.append(max(0, min(h["i0"] for h in hits) - f["i0"]))
    correct = [any(overlaps(d["i0"], d["i1"], f["i0"], f["i1"]) for _, f in truth.iterrows()) for _, d in detected.iterrows()]
    per_type = (t.assign(found=found).groupby("fault")["found"].agg(["sum", "count"])
                .rename(columns={"sum": "found", "count": "faults"}).reset_index()) if len(t) else pd.DataFrame()
    impact = t["impact_kwh"].to_numpy() if len(t) else np.array([])
    return {
        "faults": int(len(t)), "found": int(sum(found)),
        "recall": float(np.mean(found)) if found else float("nan"),
        "detections": int(len(detected)), "correct": int(sum(correct)),
        "precision": float(np.mean(correct)) if correct else float("nan"),
        "impact_weighted_recall": float(impact[np.array(found, dtype=bool)].sum() / impact.sum()) if impact.sum() else float("nan"),
        "median_delay_h": float(np.median(delays)) if delays else float("nan"),
        "per_type": per_type,
    }
