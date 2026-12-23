"""Demo stations: fictional plants placed on real weather, with simulated meter readings and known faults.

The weather is real (NREL TMY3). The plants, their meter readings, the faults and the site loads are
SIMULATED from that weather with the physics in solar.py / wind.py. Every frame built here carries
`is_simulated = True`, and the app labels it. The faults are injected on purpose so the anomaly detector
can be scored against a known answer, which real SCADA data rarely gives you.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from energyiq import solar, wind
from energyiq.config import SAMPLE_DIR, SOURCES


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    kind: str  # "solar" | "wind"
    site: str  # key in sites.json
    rated_kw: float  # AC rating (solar) or nameplate (wind)
    # solar
    dc_kw: float = 0.0
    tilt: float = 0.0
    # wind
    turbine: str = ""
    n_turbines: int = 0
    hub_height: float = 0.0
    # site load used for production vs consumption (simulated)
    load_mean_kw: float = 0.0


STATIONS = [
    Station("PV-PIED", "Piedmont Solar (demo)", "solar", "greensboro", rated_kw=5000 / 1.2, dc_kw=5000, tilt=30,
            load_mean_kw=900),
    Station("PV-ALEU", "Aleutian Solar (demo)", "solar", "sandpoint", rated_kw=1000 / 1.2, dc_kw=1000, tilt=45,
            load_mean_kw=450),
    Station("WT-PIED", "Piedmont Wind (demo)", "wind", "greensboro", rated_kw=4 * 2400, turbine="N117/2400",
            n_turbines=4, hub_height=120, load_mean_kw=900),
    Station("WT-ALEU", "Aleutian Wind (demo)", "wind", "sandpoint", rated_kw=6 * 2350, turbine="E-82/2350",
            n_turbines=6, hub_height=84, load_mean_kw=450),
]
BY_ID = {s.station_id: s for s in STATIONS}

FAULTS = {
    "solar": [("inverter_trip", (24, 72)), ("string_outage", (96, 240)), ("soiling", (480, 960)),
              ("curtailment", (6, 30)), ("sensor_flatline", (6, 18))],
    "wind": [("turbine_down", (48, 168)), ("farm_stop", (6, 48)), ("icing", (24, 72)),
             ("curtailment", (6, 24)), ("yaw_misalignment", (240, 480)), ("sensor_flatline", (6, 18))],
}


def sites() -> dict:
    return json.loads((SAMPLE_DIR / "sites.json").read_text())


@lru_cache(maxsize=8)
def weather(site: str) -> pd.DataFrame:
    meta = sites()[site]
    df = pd.read_csv(SAMPLE_DIR / meta["file"], parse_dates=["ts"])
    return df


@lru_cache(maxsize=1)
def power_curves() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DIR / SOURCES["power_curves"]["file"])


def curve(turbine: str) -> pd.DataFrame:
    c = power_curves()
    c = c[c["turbine"] == turbine]
    if c.empty:
        raise KeyError(f"No power curve for turbine {turbine!r}")
    return c


def expected_output(st: Station, w: pd.DataFrame | None = None) -> pd.DataFrame:
    """Physics model output for a station and its weather (hourly)."""
    w = weather(st.site) if w is None else w
    site = sites()[st.site]
    if st.kind == "solar":
        out = solar.pv_output(w, site, solar.PVSystem(dc_kw=st.dc_kw, tilt=st.tilt))
    else:
        out = wind.wind_output(w, curve(st.turbine), wind.WindFarm(st.turbine, st.n_turbines, st.hub_height))
    return pd.concat([w.reset_index(drop=True), out.reset_index(drop=True)], axis=1)


def _plan_events(st: Station, ts: pd.Series, rng: np.random.Generator, n_cycles: int = 2) -> list[dict]:
    """Non-overlapping fault windows spread over the year."""
    kinds = FAULTS[st.kind]
    plan = [k for _ in range(n_cycles) for k in kinds]
    rng.shuffle(plan)
    n = len(ts)
    slot = n // (len(plan) + 1)
    events = []
    for i, (kind, (lo, hi)) in enumerate(plan):
        dur = int(rng.integers(lo, hi + 1))
        if kind == "icing":  # only in the cold months
            winter = np.flatnonzero(ts.dt.month.isin([1, 2, 3, 11, 12]).to_numpy())
            start = int(rng.choice(winter[winter < n - dur]))
        else:
            base = (i + 1) * slot - slot // 2
            start = int(np.clip(base + rng.integers(-slot // 4, slot // 4), 0, n - dur - 1))
            if kind in ("inverter_trip", "curtailment", "sensor_flatline") and st.kind == "solar":
                # start in the morning so the fault matters
                start = start - (start % 24) + 9
        end = min(start + dur, n)
        if any(not (end <= e["i0"] or start >= e["i1"]) for e in events):
            continue
        events.append({"station_id": st.station_id, "fault": kind, "i0": start, "i1": end})
    return sorted(events, key=lambda e: e["i0"])


def _true_plant_output(st: Station, w: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """What the plant really delivers: like the design model but not identical, as in real life.

    Solar: tilt off by 3 deg, stronger temperature loss, a bit more soiling/wiring loss.
    Wind: wind shear changes with time of day (stable nights, mixed afternoons) instead of one fixed value,
    and the turbines sit 3% under their brochure curve.
    """
    site = sites()[st.site]
    if st.kind == "solar":
        sys_true = solar.PVSystem(dc_kw=st.dc_kw, tilt=st.tilt + 3, gamma=-0.0045, losses=0.16)
        out = solar.pv_output(w, site, sys_true)["expected_kw"].to_numpy()
        ar_sd = 0.025
    else:
        h = w["ts"].dt.hour.to_numpy()
        local_solar_hour = (h + 12) % 24  # rough; only the daily cycle matters here
        alpha = 0.17 + 0.07 * np.cos(2 * np.pi * (local_solar_hour - 2) / 24)  # 0.10 afternoon .. 0.24 night
        c = curve(st.turbine).copy()
        c["power_kw"] *= 0.97
        v_hub = w["wind_ms"] * (st.hub_height / 10.0) ** alpha
        rho = wind.air_density(w["temp_c"].fillna(w["temp_c"].median()), w["pressure_hpa"].fillna(1013.25))
        v_eq = wind.density_corrected_speed(v_hub, rho)
        out = wind.power_from_curve(v_eq.to_numpy(), c) * st.n_turbines * 0.92
        ar_sd = 0.06
    # correlated (AR(1)) multiplicative error: gusts, cloud edges, metering
    eps = np.zeros(len(w))
    z = rng.normal(0, ar_sd, len(w))
    for i in range(1, len(w)):
        eps[i] = 0.6 * eps[i - 1] + z[i]
    return np.clip(out * (1 + eps), 0, None)


def simulate(st: Station, seed: int = 7, with_faults: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly simulated meter readings (`power_kw`), the design-model expectation (`expected_kw`)
    and the ground-truth fault table."""
    rng = np.random.default_rng(seed + sum(map(ord, st.station_id)))
    df = expected_output(st)
    ts = df["ts"]
    true_kw = _true_plant_output(st, df, rng)
    meas = true_kw.copy()
    if st.kind == "solar":  # slow degradation over the year
        meas *= 1 - 0.006 * np.arange(len(df)) / len(df)
    events = _plan_events(st, ts, rng) if with_faults else []
    for e in events:
        sl = slice(e["i0"], e["i1"])
        k = e["fault"]
        if k in ("inverter_trip", "farm_stop"):
            meas[sl] = 0.0
        elif k == "string_outage":
            meas[sl] *= 0.75
        elif k == "soiling":
            ramp = np.linspace(1.0, 0.82, e["i1"] - e["i0"])
            meas[sl] *= ramp
        elif k == "curtailment":
            cap = 0.4 * st.rated_kw
            meas[sl] = np.minimum(meas[sl], cap)
        elif k == "sensor_flatline":
            meas[sl] = meas[e["i0"]] if meas[e["i0"]] > 0 else 0.37 * st.rated_kw
        elif k == "turbine_down":
            meas[sl] *= (st.n_turbines - 1) / st.n_turbines
        elif k == "icing":
            v = df["v_hub"].to_numpy()[sl]
            meas[sl] = np.where(v > 5, meas[sl] * 0.3, meas[sl])
        elif k == "yaw_misalignment":
            meas[sl] *= 0.9
        e["start"] = ts.iloc[e["i0"]]
        e["end"] = ts.iloc[e["i1"] - 1] + pd.Timedelta(hours=1)
        e["hours"] = e["i1"] - e["i0"]
        # energy the meter got wrong or the plant lost; for a stuck sensor this is a metering error, not a loss
        e["impact_kwh"] = float(np.abs(true_kw[sl] - meas[sl]).sum())
        e["detectable"] = e["impact_kwh"] >= 0.5 * st.rated_kw  # at least half an hour at rated power
    meas = np.clip(meas, 0, st.rated_kw * 1.02)
    df["power_kw"] = np.round(meas, 2)
    df["station_id"] = st.station_id
    df["is_simulated"] = True
    truth = pd.DataFrame(events, columns=["station_id", "fault", "i0", "i1", "start", "end", "hours", "impact_kwh", "detectable"])
    return df, truth


def site_load(st: Station, seed: int = 11) -> pd.Series:
    """Simulated site consumption (kW): business-hours profile + weekend dip + heating/cooling from real temperature."""
    w = weather(st.site)
    rng = np.random.default_rng(seed + sum(map(ord, st.site)))
    h = w["ts"].dt.hour.to_numpy()
    dow = w["ts"].dt.dayofweek.to_numpy()
    daily = 0.65 + 0.35 * np.exp(-((h - 13.5) ** 2) / (2 * 3.5**2))
    weekly = np.where(dow >= 5, 0.75, 1.0)
    t = w["temp_c"].fillna(w["temp_c"].median()).to_numpy()
    hvac = 1 + 0.012 * np.clip(t - 22, 0, None) + 0.008 * np.clip(14 - t, 0, None)
    load = st.load_mean_kw * daily * weekly * hvac * (1 + rng.normal(0, 0.04, len(w)))
    return pd.Series(np.round(load / load.mean() * st.load_mean_kw, 2), index=w.index, name="load_kw")


@lru_cache(maxsize=8)
def _cached(station_id: str, seed: int):
    return simulate(BY_ID[station_id], seed)


def readings(station_id: str, seed: int = 7) -> pd.DataFrame:
    return _cached(station_id, seed)[0].copy()


def truth(station_id: str, seed: int = 7) -> pd.DataFrame:
    return _cached(station_id, seed)[1].copy()


def station_table() -> pd.DataFrame:
    rows = []
    for s in STATIONS:
        d = asdict(s)
        d["location_weather"] = sites()[s.site]["name"] + ", " + sites()[s.site]["state"]
        rows.append(d)
    return pd.DataFrame(rows)
