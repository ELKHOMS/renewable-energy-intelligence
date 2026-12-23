"""Production KPIs, weather relationships, production vs consumption, station comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energyiq.stations import Station


def station_kpis(df: pd.DataFrame, st: Station) -> dict:
    """Energy and efficiency indicators for one station over the rows given (hourly kW)."""
    hours = len(df)
    e_mwh = df["power_kw"].sum() / 1000.0
    out = {
        "station_id": st.station_id, "name": st.name, "kind": st.kind,
        "rated_mw": st.rated_kw / 1000.0, "energy_mwh": e_mwh,
        "capacity_factor": e_mwh * 1000 / (st.rated_kw * hours) if hours else np.nan,
        "full_load_hours": e_mwh * 1000 / st.rated_kw,
        "peak_kw": float(df["power_kw"].max()),
    }
    if "expected_kw" in df:
        resource = df["expected_kw"] > 0.02 * st.rated_kw
        producing = df["power_kw"] > 0.01 * st.rated_kw
        out["availability"] = float((producing & resource).sum() / max(resource.sum(), 1))
        out["expected_mwh"] = df["expected_kw"].sum() / 1000.0
        # + means the plant beat the design model, - means it fell short (faults, losses, a weaker site than assumed)
        out["vs_design_pct"] = 100 * (e_mwh / out["expected_mwh"] - 1) if out["expected_mwh"] else np.nan
    if st.kind == "solar":
        out["specific_yield_kwh_per_kwp"] = e_mwh * 1000 / st.dc_kw
        if "poa" in df:
            ref_yield = df["poa"].sum() / 1000.0  # kWh/m2 = reference yield in hours at 1 kW/m2
            out["performance_ratio"] = (e_mwh * 1000 / st.dc_kw) / ref_yield if ref_yield else np.nan
            out["poa_kwh_m2"] = ref_yield
    else:
        if "v_hub" in df:
            out["mean_wind_hub_ms"] = float(df["v_hub"].mean())
    return out


def monthly(df: pd.DataFrame, st: Station) -> pd.DataFrame:
    rows = []
    for m, g in df.groupby(df["ts"].dt.to_period("M")):
        k = station_kpis(g, st)
        k["month"] = str(m)
        rows.append(k)
    cols = ["month", "energy_mwh", "capacity_factor", "availability", "vs_design_pct"]
    cols += ["performance_ratio", "poa_kwh_m2"] if st.kind == "solar" else ["mean_wind_hub_ms"]
    return pd.DataFrame(rows)[[c for c in cols if c in pd.DataFrame(rows).columns]]


def compare(frames: dict[str, pd.DataFrame], stations: dict[str, Station]) -> pd.DataFrame:
    return pd.DataFrame([station_kpis(frames[s], stations[s]) for s in frames])


def solar_irradiance_response(df: pd.DataFrame, st: Station, bin_w: int = 50) -> pd.DataFrame:
    """Median output (as % of DC rating) by plane-of-array irradiance bin."""
    d = df[df["poa"] > 10].copy()
    d["poa_bin"] = (d["poa"] // bin_w * bin_w + bin_w / 2).astype(int)
    g = d.groupby("poa_bin")
    return pd.DataFrame({"output_pct_dc": 100 * g["power_kw"].median() / st.dc_kw, "hours": g.size()}).reset_index()


def temperature_coefficient(df: pd.DataFrame, st: Station) -> dict:
    """Estimate the plant's power temperature coefficient from data: regress output per unit irradiance
    on cell temperature, using high-irradiance hours only (where the inverter is not clipping)."""
    d = df[(df["poa"] > 600) & (df["power_kw"] < 0.97 * st.rated_kw) & (df["power_kw"] > 0.05 * st.rated_kw)]
    if len(d) < 50:
        return {"gamma_per_c": np.nan, "hours": len(d)}
    y = d["power_kw"] / d["poa"]
    x = d["t_cell"]
    slope, intercept = np.polyfit(x, y, 1)
    y25 = intercept + slope * 25.0
    return {"gamma_per_c": float(slope / y25), "hours": int(len(d)), "design_gamma_per_c": -0.0037}


def empirical_power_curve(df: pd.DataFrame, st: Station, curve: pd.DataFrame, bin_w: float = 0.5) -> pd.DataFrame:
    """Measured output by hub-height wind speed bin vs the manufacturer curve (scaled to the farm)."""
    d = df[df["v_hub"].notna()].copy()
    d["v_bin"] = (d["v_hub"] // bin_w * bin_w + bin_w / 2).round(2)
    g = d.groupby("v_bin")
    out = pd.DataFrame({"measured_kw": g["power_kw"].median(), "hours": g.size()}).reset_index()
    c = curve.dropna(subset=["power_kw"]).sort_values("wind_ms")
    out["manufacturer_kw"] = np.interp(out["v_bin"], c["wind_ms"], c["power_kw"], left=0, right=0) * st.n_turbines
    return out[out["hours"] >= 5]


def wind_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Capacity factor by season and time of day: shows when the wind resource is there."""
    d = df.copy()
    d["season"] = d["ts"].dt.month.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                        6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    d["hour"] = d["ts"].dt.hour
    return d.groupby(["season", "hour"])["power_kw"].mean().reset_index()


def production_vs_consumption(prod_kw: pd.Series, load_kw: pd.Series) -> dict:
    """Self-consumption and self-sufficiency of a site that uses its own generation first."""
    used = np.minimum(prod_kw, load_kw)
    prod, load = prod_kw.sum(), load_kw.sum()
    return {
        "production_mwh": prod / 1000, "consumption_mwh": load / 1000,
        "self_consumed_mwh": used.sum() / 1000,
        "exported_mwh": (prod_kw - used).sum() / 1000,
        "imported_mwh": (load_kw - used).sum() / 1000,
        "self_consumption_pct": 100 * used.sum() / prod if prod else np.nan,
        "self_sufficiency_pct": 100 * used.sum() / load if load else np.nan,
        "hours_fully_covered_pct": 100 * float((prod_kw >= load_kw).mean()),
    }


def complementarity(solar_kw: pd.Series, wind_kw: pd.Series) -> dict:
    """How well solar and wind at the same site fill each other's gaps."""
    daily = pd.DataFrame({"solar": solar_kw.to_numpy(), "wind": wind_kw.to_numpy()})
    hourly_corr = float(daily.corr().iloc[0, 1])
    monthly_s = solar_kw.groupby(solar_kw.index // 730).sum()
    monthly_w = wind_kw.groupby(wind_kw.index // 730).sum()
    return {"hourly_correlation": hourly_corr, "monthly_correlation": float(np.corrcoef(monthly_s, monthly_w)[0, 1])}
