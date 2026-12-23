"""Download and parse the real public inputs: TMY3 weather, turbine power curves, OWID country data."""

from __future__ import annotations

import io
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from energyiq.config import NOMINAL_YEAR, RAW_DIR, SAMPLE_DIR, SOURCES

log = logging.getLogger(__name__)

OWID_COLUMNS = ["country", "year", "iso_code", "population", "electricity_demand", "electricity_generation",
                "solar_electricity", "wind_electricity", "renewables_electricity", "solar_share_elec",
                "wind_share_elec", "renewables_share_elec"]
TURBINES = ["E-82/2350", "V112/3000", "N117/2400", "E-70/2300"]


def download(key: str, dest_dir: Path = RAW_DIR, timeout: int = 120) -> Path:
    src = SOURCES[key]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(src["url"]).name
    with urllib.request.urlopen(src["url"], timeout=timeout) as r:
        dest.write_bytes(r.read())
    log.info("downloaded %s -> %s", key, dest)
    return dest


def parse_tmy3(source) -> tuple[dict, pd.DataFrame]:
    """Parse an NREL TMY3 file (2 header lines). Returns site metadata and an hourly frame.

    TMY3 stamps are local standard time at the END of each hour (01:00 = 00:00-01:00, 24:00 = 23:00-24:00).
    We keep the hour-ending convention in `ts_end` and give `ts` as the start of the hour. TMY months come
    from different real years, so all rows are placed on one nominal year.
    """
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="latin-1")
    else:
        text = source.read().decode("latin-1") if hasattr(source, "read") else str(source)
    first, rest = text.split("\n", 1)
    parts = [p.strip().strip('"') for p in first.split(",")]
    if len(parts) < 7:
        raise ValueError("Not a TMY3 file: the first line must hold site id, name, state, tz, lat, lon, elevation.")
    meta = {"site_id": parts[0], "name": parts[1].title(), "state": parts[2], "tz_offset": float(parts[3]),
            "lat": float(parts[4]), "lon": float(parts[5]), "elevation_m": float(parts[6])}
    raw = pd.read_csv(io.StringIO(rest))
    need = {"Date (MM/DD/YYYY)", "Time (HH:MM)", "GHI (W/m^2)", "DNI (W/m^2)", "DHI (W/m^2)", "Dry-bulb (C)",
            "Wspd (m/s)", "Pressure (mbar)"}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"TMY3 file is missing columns: {sorted(missing)}")
    md = raw["Date (MM/DD/YYYY)"].str.slice(0, 5)
    hour_end = raw["Time (HH:MM)"].str.slice(0, 2).astype(int)
    start = pd.to_datetime(f"{NOMINAL_YEAR}/" + md, format="%Y/%m/%d") + pd.to_timedelta(hour_end - 1, unit="h")
    df = pd.DataFrame({
        "ts": start,
        "ghi": raw["GHI (W/m^2)"].astype(float),
        "dni": raw["DNI (W/m^2)"].astype(float),
        "dhi": raw["DHI (W/m^2)"].astype(float),
        "temp_c": raw["Dry-bulb (C)"].astype(float),
        "wind_ms": raw["Wspd (m/s)"].astype(float),
        "pressure_hpa": raw["Pressure (mbar)"].astype(float),
        "source_year": raw["Date (MM/DD/YYYY)"].str.slice(6, 10).astype(int),
    })
    for c in ("ghi", "dni", "dhi"):
        df.loc[df[c] < 0, c] = np.nan
    df.loc[(df["wind_ms"] < 0) | (df["wind_ms"] > 60), "wind_ms"] = np.nan
    df.loc[(df["pressure_hpa"] < 500) | (df["pressure_hpa"] > 1100), "pressure_hpa"] = np.nan
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return meta, df


def owid_subset(df: pd.DataFrame, min_year: int = 2000) -> pd.DataFrame:
    missing = set(OWID_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"OWID file is missing columns: {sorted(missing)}")
    out = df.loc[df["year"] >= min_year, OWID_COLUMNS].copy()
    keep = out[["electricity_generation", "solar_electricity", "wind_electricity"]].notna().any(axis=1)
    return out[keep].reset_index(drop=True)


def curves_subset(df: pd.DataFrame, turbines=TURBINES) -> pd.DataFrame:
    """Long format: turbine, wind_ms, power_kw."""
    sub = df[df["turbine_type"].isin(turbines)].set_index("turbine_type")
    long = sub.stack().rename("power_w").reset_index()
    long.columns = ["turbine", "wind_ms", "power_w"]
    long["wind_ms"] = long["wind_ms"].astype(float)
    long = long.dropna(subset=["power_w"])
    long["power_kw"] = long["power_w"] / 1000.0
    return long[["turbine", "wind_ms", "power_kw"]].sort_values(["turbine", "wind_ms"]).reset_index(drop=True)


def prepare_all(raw_dir: Path = RAW_DIR, out_dir: Path = SAMPLE_DIR) -> dict:
    """Rebuild data/sample from the raw downloads (used by scripts/prepare_data.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = {}
    for key, sid in (("tmy3_greensboro", "greensboro"), ("tmy3_sandpoint", "sandpoint")):
        path = raw_dir / Path(SOURCES[key]["url"]).name
        meta, df = parse_tmy3(path)
        df.to_csv(out_dir / SOURCES[key]["file"], index=False, float_format="%.2f")
        sites[sid] = {**meta, "source": key, "file": SOURCES[key]["file"]}
    (out_dir / "sites.json").write_text(json.dumps(sites, indent=2))
    curves = curves_subset(pd.read_csv(raw_dir / "power_curves.csv"))
    curves.to_csv(out_dir / SOURCES["power_curves"]["file"], index=False)
    owid = owid_subset(pd.read_csv(raw_dir / "owid-energy-data.csv"))
    owid.to_csv(out_dir / SOURCES["owid_energy"]["file"], index=False, float_format="%.4g")
    return {"sites": list(sites), "curves": curves["turbine"].nunique(), "owid_rows": len(owid)}
