"""Wind resource and turbine output: hub-height extrapolation, air density, manufacturer power curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

R_DRY_AIR = 287.05


def hub_height_speed(v_ref: pd.Series, h_ref: float, h_hub: float, alpha: float = 0.14) -> pd.Series:
    """Power-law extrapolation. alpha 0.14 is the open-terrain default (IEC 61400-1 uses 0.2 for loads)."""
    return v_ref * (h_hub / h_ref) ** alpha


def air_density(temp_c: pd.Series, pressure_hpa: pd.Series) -> pd.Series:
    return (pressure_hpa * 100.0) / (R_DRY_AIR * (temp_c + 273.15))


def density_corrected_speed(v: pd.Series, rho: pd.Series, rho0: float = 1.225) -> pd.Series:
    """IEC 61400-12-1 correction for pitch-regulated turbines: v_n = v (rho / rho0)^(1/3)."""
    return v * (rho / rho0) ** (1.0 / 3.0)


def power_from_curve(v: np.ndarray, curve: pd.DataFrame, cut_out: float = 25.0) -> np.ndarray:
    """Interpolate a power curve (columns wind_ms, power_kw); zero above cut-out."""
    c = curve.dropna(subset=["power_kw"]).sort_values("wind_ms")
    p = np.interp(np.nan_to_num(v, nan=0.0), c["wind_ms"].to_numpy(), c["power_kw"].to_numpy(), left=0.0, right=0.0)
    p[np.asarray(v) > cut_out] = 0.0
    return p


@dataclass(frozen=True)
class WindFarm:
    turbine: str
    n_turbines: int
    hub_height: float
    alpha: float = 0.14
    losses: float = 0.08  # wake, electrical, availability allowance

    def rated_kw(self, curve: pd.DataFrame) -> float:
        return float(curve["power_kw"].max()) * self.n_turbines


def wind_output(w: pd.DataFrame, curve: pd.DataFrame, farm: WindFarm, h_ref: float = 10.0) -> pd.DataFrame:
    v_hub = hub_height_speed(w["wind_ms"], h_ref, farm.hub_height, farm.alpha)
    rho = air_density(w["temp_c"].fillna(w["temp_c"].median()), w["pressure_hpa"].fillna(1013.25))
    v_eq = density_corrected_speed(v_hub, rho)
    per_turbine = power_from_curve(v_eq.to_numpy(), curve)
    expected = per_turbine * farm.n_turbines * (1 - farm.losses)
    return pd.DataFrame({"v_hub": v_hub, "air_density": rho, "v_equiv": v_eq, "expected_kw": expected}, index=w.index)
