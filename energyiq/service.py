"""One place that runs the whole analysis for a station, so the app, API, CLI and reports agree."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from energyiq import anomaly, kpis, solar
from energyiq import stations as S

UPLOAD_REQUIRED = {"solar": ["ts", "power_kw", "ghi"], "wind": ["ts", "power_kw", "wind_ms"]}


@lru_cache(maxsize=8)
def analyze_station(station_id: str, seed: int = 7) -> dict:
    st = S.BY_ID[station_id]
    df = S.readings(station_id, seed)
    truth = S.truth(station_id, seed)
    best, expected, choice = anomaly.choose_expected(df, st.kind, st.rated_kw)
    events = anomaly.detect(df, expected, st.rated_kw, st.kind)
    return {
        "station": st, "readings": df, "truth": truth,
        "kpis": kpis.station_kpis(df, st), "monthly": kpis.monthly(df, st),
        "expected_model": best, "expected": expected, "model_choice": choice,
        "events": events, "evaluation": anomaly.evaluate(events, truth),
    }


def validate_upload(df: pd.DataFrame, kind: str, rated_kw: float) -> tuple[pd.DataFrame, list[str]]:
    """Check an uploaded hourly CSV. Returns the cleaned frame and a list of notes. Raises ValueError with a
    plain message when the file cannot be used."""
    if kind not in UPLOAD_REQUIRED:
        raise ValueError("kind must be 'solar' or 'wind'")
    if not rated_kw or rated_kw <= 0:
        raise ValueError("Enter the plant's rated power in kW (a positive number).")
    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    d = d.rename(columns={"timestamp": "ts", "time": "ts", "datetime": "ts", "power": "power_kw", "wind_speed": "wind_ms",
                          "temperature": "temp_c", "temp": "temp_c"})
    missing = [c for c in UPLOAD_REQUIRED[kind] if c not in d.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}. Needed for {kind}: {', '.join(UPLOAD_REQUIRED[kind])}.")
    notes = []
    d["ts"] = pd.to_datetime(d["ts"], errors="coerce")
    bad_ts = d["ts"].isna().sum()
    if bad_ts:
        notes.append(f"{bad_ts} row(s) with an unreadable timestamp were dropped.")
    d = d.dropna(subset=["ts"])
    for c in d.columns.drop("ts"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    neg = (d["power_kw"] < 0).sum()
    if neg:
        notes.append(f"{neg} negative power reading(s) set to 0 (night-time inverter draw).")
        d.loc[d["power_kw"] < 0, "power_kw"] = 0.0
    over = (d["power_kw"] > 1.2 * rated_kw).sum()
    if over:
        notes.append(f"{over} reading(s) above 120% of the rating: check the unit (kW vs W) or the rating.")
    dup = d["ts"].duplicated().sum()
    if dup:
        notes.append(f"{dup} duplicate timestamp(s) removed.")
        d = d.drop_duplicates("ts")
    d = d.sort_values("ts").reset_index(drop=True)
    if len(d) < 24 * 60:
        raise ValueError(f"Only {len(d)} hourly rows. At least 60 days are needed to learn what normal output looks like.")
    step = d["ts"].diff().median()
    if step != pd.Timedelta(hours=1):
        notes.append(f"Median time step is {step}; the data was averaged to hourly.")
        d = d.set_index("ts").resample("1h").mean().dropna(subset=["power_kw"]).reset_index()
    if "temp_c" not in d:
        d["temp_c"] = np.nan
        notes.append("No temperature column: temperature effects are not modelled.")
    return d, notes


def analyze_upload(df: pd.DataFrame, kind: str, rated_kw: float, lat: float | None = None, lon: float | None = None,
                   tz_offset: float | None = None) -> dict:
    d, notes = validate_upload(df, kind, rated_kw)
    if kind == "solar" and None not in (lat, lon, tz_offset):
        d["zenith"] = solar.solar_position(d["ts"], lat, lon, tz_offset)["zenith"].to_numpy()
    expected = anomaly.learned_expected(d, kind)
    events = anomaly.detect(d, expected, rated_kw, kind)
    cf = d["power_kw"].sum() / (rated_kw * len(d))
    return {"readings": d.assign(expected_ml_kw=expected), "notes": notes, "events": events,
            "summary": {"hours": len(d), "energy_mwh": d["power_kw"].sum() / 1000, "capacity_factor": cf,
                        "from": d["ts"].min(), "to": d["ts"].max(), "expected_model": "gradient boosting on weather"}}
