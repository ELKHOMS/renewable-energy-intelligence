"""Solar geometry and a PV performance model (no external solar libraries).

Solar position: Spencer (1971) declination and equation of time, evaluated at the middle of each hour.
Plane of array: beam + isotropic sky diffuse + ground-reflected (Liu-Jordan).
Module temperature: NOCT model. DC power: linear temperature coefficient. AC: fixed inverter efficiency
and clipping at the inverter rating.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def solar_position(ts: pd.Series, lat: float, lon: float, tz_offset: float, mid_hour: bool = True) -> pd.DataFrame:
    """Zenith and azimuth (degrees) for local-standard-time timestamps."""
    t = pd.to_datetime(ts)
    if mid_hour:
        t = t + pd.Timedelta(minutes=30)
    doy = t.dt.dayofyear.to_numpy()
    hour = (t.dt.hour + t.dt.minute / 60.0).to_numpy()
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))  # minutes
    solar_time = hour * 60 + eot + 4 * lon - 60 * tz_offset  # minutes
    ha = np.radians(solar_time / 4.0 - 180.0)
    phi = np.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    cosz = np.clip(cosz, -1, 1)
    zen = np.arccos(cosz)
    sin_az = -np.sin(ha) * np.cos(decl) / np.maximum(np.sin(zen), 1e-9)
    cos_az = (np.sin(decl) - np.sin(phi) * cosz) / np.maximum(np.cos(phi) * np.sin(zen), 1e-9)
    az = (np.degrees(np.arctan2(sin_az, cos_az)) + 360) % 360  # 0 = north, 180 = south
    return pd.DataFrame({"zenith": np.degrees(zen), "azimuth": az}, index=ts.index)


def aoi_cos(zenith, azimuth, tilt: float, surface_azimuth: float):
    z, a = np.radians(zenith), np.radians(azimuth)
    b, ga = np.radians(tilt), np.radians(surface_azimuth)
    return np.cos(z) * np.cos(b) + np.sin(z) * np.sin(b) * np.cos(a - ga)


def poa_irradiance(w: pd.DataFrame, pos: pd.DataFrame, tilt: float, surface_azimuth: float = 180.0,
                   albedo: float = 0.2) -> pd.Series:
    cos_i = np.clip(aoi_cos(pos["zenith"], pos["azimuth"], tilt, surface_azimuth), 0, None)
    sun_up = pos["zenith"] < 90
    beam = np.where(sun_up, w["dni"].fillna(0) * cos_i, 0.0)
    sky = w["dhi"].fillna(0) * (1 + np.cos(np.radians(tilt))) / 2
    ground = w["ghi"].fillna(0) * albedo * (1 - np.cos(np.radians(tilt))) / 2
    return pd.Series(np.clip(beam + sky + ground, 0, 1500), index=w.index, name="poa")


def clear_sky_ghi(pos: pd.DataFrame) -> pd.Series:
    """Haurwitz clear-sky GHI (W/m2). Used for day-ahead features: needs no weather."""
    cz = np.cos(np.radians(pos["zenith"].clip(upper=90)))
    ghi = np.where(cz > 0, 1098 * cz * np.exp(-0.059 / np.maximum(cz, 1e-3)), 0.0)
    return pd.Series(ghi, index=pos.index, name="clear_sky_ghi")


@dataclass(frozen=True)
class PVSystem:
    dc_kw: float
    tilt: float
    azimuth: float = 180.0
    dc_ac_ratio: float = 1.2
    gamma: float = -0.0037  # per degC, typical crystalline silicon
    noct: float = 45.0
    losses: float = 0.14  # soiling, wiring, mismatch, availability allowance
    inverter_eff: float = 0.97

    @property
    def ac_kw(self) -> float:
        return self.dc_kw / self.dc_ac_ratio


def pv_output(w: pd.DataFrame, site: dict, system: PVSystem) -> pd.DataFrame:
    """Expected AC output (kW) for each hour, with the intermediate quantities."""
    pos = solar_position(w["ts"], site["lat"], site["lon"], site["tz_offset"])
    poa = poa_irradiance(w, pos, system.tilt, system.azimuth)
    t_cell = w["temp_c"].fillna(w["temp_c"].median()) + poa / 800.0 * (system.noct - 20.0)
    dc = system.dc_kw * poa / 1000.0 * (1 + system.gamma * (t_cell - 25.0)) * (1 - system.losses)
    ac = np.clip(dc * system.inverter_eff, 0, system.ac_kw)
    return pd.DataFrame({"zenith": pos["zenith"], "poa": poa, "t_cell": t_cell, "expected_kw": ac,
                         "clear_sky_ghi": clear_sky_ghi(pos)}, index=w.index)
