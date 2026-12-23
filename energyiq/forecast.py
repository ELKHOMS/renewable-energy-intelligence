"""Forecasting: hourly day-ahead station output, and annual country-level solar/wind generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

METHODS = ["persistence", "recent_profile", "blend", "gradient_boosting"]


def _features(d: pd.DataFrame, kind: str, with_weather: bool) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["hour"] = d["ts"].dt.hour
    p = d["power_kw"]
    X["lag24"] = p.shift(24)
    X["lag48"] = p.shift(48)
    X["lag168"] = p.shift(168)
    X["mean_prev_day"] = p.shift(24).rolling(24, min_periods=12).mean()
    if kind == "solar" and "clear_sky_ghi" in d:
        cs = d["clear_sky_ghi"]
        X["clear_sky_ghi"] = cs  # astronomy, known in advance
        # how sunny yesterday was relative to clear sky (cloudy spells tend to persist)
        X["clearness_prev_day"] = (p.shift(24).rolling(24, min_periods=12).sum()
                                   / cs.shift(24).rolling(24, min_periods=12).sum().replace(0, np.nan))
    if with_weather:
        cols = ["ghi", "dni", "dhi", "temp_c"] if kind == "solar" else ["wind_ms", "temp_c", "pressure_hpa"]
        for c in cols:
            if c in d:
                X[c] = d[c]
    return X


def backtest(df: pd.DataFrame, kind: str, rated_kw: float, start_month: int = 4, every_n_days: int = 3,
             retrain_every: int = 5, with_weather: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin day-ahead test: at midnight of every `every_n_days`-th day from `start_month` on, forecast
    that day's 24 hours using only data before midnight (the model is retrained every `retrain_every` origins).
    Returns per-method scores and the hourly predictions. Skill is 1 - RMSE / RMSE(persistence), the usual
    forecast skill score; nMAE is also given.

    with_weather=True feeds the model the ACTUAL weather of the forecast day. That is an upper bound for what a
    perfect weather forecast would give; it is labelled as such and never mixed with the honest results."""
    d = df.sort_values("ts").reset_index(drop=True)
    X = _features(d, kind, with_weather)
    y = d["power_kw"]
    day = d["ts"].dt.normalize()
    all_days = day.drop_duplicates()
    test_days = all_days[all_days.dt.month >= start_month].iloc[::every_n_days]
    preds = []
    model = None
    for i, t0 in enumerate(test_days):
        te = day == t0
        past = d["ts"] < t0
        if model is None or i % retrain_every == 0:
            ok = past & X.notna().all(axis=1)
            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
            model.fit(X[ok], y[ok])  # HistGB handles the few missing lags natively
        hist = d[past]
        prof = hist.tail(14 * 24).groupby(hist.tail(14 * 24)["ts"].dt.hour)["power_kw"].mean()
        out = pd.DataFrame({"ts": d.loc[te, "ts"], "actual": y[te]})
        out["persistence"] = X.loc[te, "lag24"].to_numpy()
        out["recent_profile"] = d.loc[te, "ts"].dt.hour.map(prof).to_numpy()
        out["blend"] = 0.5 * out["persistence"].fillna(out["recent_profile"]) + 0.5 * out["recent_profile"]
        out["gradient_boosting"] = np.clip(model.predict(X[te]), 0, rated_kw)
        preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    rows = []
    P = P.dropna(subset=["persistence"])
    base = np.sqrt(np.mean((P["actual"] - P["persistence"]) ** 2))
    for m in METHODS:
        err = np.abs(P["actual"] - P[m])
        rmse = np.sqrt(np.mean((P["actual"] - P[m]) ** 2))
        rows.append({"method": m, "nmae_pct": 100 * err.mean() / rated_kw, "nrmse_pct": 100 * rmse / rated_kw,
                     "skill_vs_persistence": 1 - rmse / base if base else np.nan})
    return pd.DataFrame(rows), P


def next_day(df: pd.DataFrame, kind: str, rated_kw: float, with_weather: bool = False) -> pd.DataFrame:
    """Train on everything except the last day and forecast the last day of the data (the 'tomorrow' of a demo)."""
    d = df.sort_values("ts").reset_index(drop=True)
    X = _features(d, kind, with_weather)
    last = d["ts"].dt.normalize() == d["ts"].dt.normalize().max()
    ok = ~last & X.notna().all(axis=1)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(X[ok], d.loc[ok, "power_kw"])
    return pd.DataFrame({"ts": d.loc[last, "ts"], "forecast_kw": np.clip(m.predict(X[last]), 0, rated_kw),
                         "actual_kw": d.loc[last, "power_kw"]})


# ---------------- annual, country level ----------------

def _annual_predict(hist: pd.Series, years_ahead: int, method: str) -> float:
    h = hist.dropna()
    if h.empty:
        return np.nan
    last = h.iloc[-1]
    if method == "naive":
        return float(last)
    tail = h.iloc[-5:]
    if method == "linear_trend":
        if len(tail) < 3:
            return float(last)
        a, b = np.polyfit(tail.index.to_numpy(dtype=float), tail.to_numpy(), 1)
        return float(max(a * (h.index[-1] + years_ahead) + b, 0))
    if method == "damped_growth":
        if len(tail) < 3 or tail.iloc[0] <= 0:
            return float(last)
        cagr = (tail.iloc[-1] / tail.iloc[0]) ** (1 / (len(tail) - 1)) - 1
        cagr = float(np.clip(cagr, -0.5, 1.0))
        val, g = float(last), cagr
        for _ in range(years_ahead):
            val *= 1 + g
            g *= 0.8  # growth slows each year: new markets do not keep doubling
        return val
    raise ValueError(method)


def annual_backtest(series: pd.Series, horizon: int = 2, n_tests: int = 6) -> pd.DataFrame:
    """Predict year t from data up to t - horizon, for the last n_tests years. series: index = year."""
    s = series.dropna()
    rows = []
    for t in s.index[-n_tests:]:
        hist = s[s.index <= t - horizon]
        if len(hist) < 3:
            continue
        for m in ("naive", "linear_trend", "damped_growth"):
            p = _annual_predict(hist, horizon, m)
            rows.append({"year": int(t), "method": m, "actual": float(s[t]), "pred": p,
                         "ape": abs(p - s[t]) / s[t] if s[t] else np.nan})
    bt = pd.DataFrame(rows)
    return bt


def annual_forecast(series: pd.Series, years: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose the method with the lowest 2-year-ahead back-test error, then forecast with a range from those errors."""
    bt = annual_backtest(series)
    if bt.empty:
        raise ValueError("Need at least 5 years of data for an annual forecast.")
    score = bt.groupby("method")["ape"].median().sort_values()
    best = score.index[0]
    err = float(bt.loc[bt["method"] == best, "ape"].quantile(0.8))
    s = series.dropna()
    rows = []
    for k in range(1, years + 1):
        p = _annual_predict(s, k, best)
        rows.append({"year": int(s.index[-1] + k), "forecast": p, "low": p * max(0, 1 - err * np.sqrt(k / 2)),
                     "high": p * (1 + err * np.sqrt(k / 2)), "method": best})
    summary = score.rename("median_abs_pct_error").reset_index()
    return pd.DataFrame(rows), summary
