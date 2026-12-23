import io
import json

import numpy as np
import pandas as pd
import pytest

from energyiq import solar, sources, wind
from energyiq import stations as S
from energyiq.config import SAMPLE_DIR


def test_solar_noon_and_zenith():
    # Greensboro on the June solstice: the sun is highest near 12:20 local standard time, zenith ~ lat - 23.44
    ts = pd.Series(pd.date_range("2025-06-21 00:00", periods=24 * 60, freq="1min"))
    pos = solar.solar_position(ts, 36.1, -79.95, -5, mid_hour=False)
    noon = ts[pos["zenith"].idxmin()]
    assert pd.Timestamp("2025-06-21 12:10") <= noon <= pd.Timestamp("2025-06-21 12:35")
    assert pos["zenith"].min() == pytest.approx(36.1 - 23.44, abs=0.5)
    assert 170 < pos.loc[pos["zenith"].idxmin(), "azimuth"] < 190  # due south at noon


def test_pv_model_is_physical():
    w = S.weather("greensboro")
    site = S.sites()["greensboro"]
    sysm = solar.PVSystem(dc_kw=1000, tilt=30)
    out = solar.pv_output(w, site, sysm)
    assert (out["expected_kw"] >= 0).all() and out["expected_kw"].max() <= sysm.ac_kw + 1e-9
    assert out.loc[out["zenith"] > 100, "expected_kw"].max() == 0  # nothing at night (dawn hours keep some diffuse light)
    yield_kwh_kwp = out["expected_kw"].sum() / 1000
    assert 1150 < yield_kwh_kwp < 1550  # published PVWatts-type yields for North Carolina are ~1,300-1,450
    # hotter cells make less power at the same irradiance
    w2 = w.copy()
    w2["temp_c"] += 10
    assert solar.pv_output(w2, site, sysm)["expected_kw"].sum() < out["expected_kw"].sum()


def test_wind_curve_and_density():
    c = S.curve("E-82/2350")
    v = np.array([0, 2.5, 8.0, 14.0, 20.0, 26.0])
    p = wind.power_from_curve(v, c)
    assert p[0] == 0 and p[-1] == 0  # below cut-in and above cut-out
    assert p[3] == pytest.approx(2350, rel=1e-6)  # rated
    assert np.all(np.diff(p[:4]) > 0)
    # thinner air -> lower equivalent wind speed
    rho_cold = wind.air_density(pd.Series([-10.0]), pd.Series([1013.0]))
    rho_hot = wind.air_density(pd.Series([35.0]), pd.Series([1013.0]))
    assert rho_cold.iloc[0] > 1.3 > 1.15 > rho_hot.iloc[0]
    assert wind.hub_height_speed(pd.Series([5.0]), 10, 100).iloc[0] == pytest.approx(5 * 10**0.14)


def test_tmy3_parser_and_sample_provenance():
    raw = ('723170,"GREENSBORO",NC,-5.0,36.100,-79.950,273\n'
           "Date (MM/DD/YYYY),Time (HH:MM),GHI (W/m^2),DNI (W/m^2),DHI (W/m^2),Dry-bulb (C),Wspd (m/s),Pressure (mbar)\n"
           "01/01/1988,01:00,0,0,0,5.0,3.1,1000\n01/01/1988,24:00,-9,0,0,4.0,99,1000\n")
    meta, df = sources.parse_tmy3(io.BytesIO(raw.encode()))
    assert meta["lat"] == 36.1 and meta["tz_offset"] == -5
    assert df["ts"].iloc[0] == pd.Timestamp("2025-01-01 00:00")  # hour-ending 01:00 -> hour starting 00:00
    assert df["ts"].iloc[1] == pd.Timestamp("2025-01-01 23:00")
    assert np.isnan(df["ghi"].iloc[1]) and np.isnan(df["wind_ms"].iloc[1])  # impossible values become missing
    with pytest.raises(ValueError):
        sources.parse_tmy3(io.BytesIO(b"not,a,tmy\nfile\n"))
    sites = json.loads((SAMPLE_DIR / "sites.json").read_text())
    for s in sites.values():
        w = pd.read_csv(SAMPLE_DIR / s["file"])
        assert len(w) == 8760 and w["ghi"].max() < 1300


def test_simulation_is_labelled_reproducible_and_faults_are_known():
    a, ta = S.simulate(S.BY_ID["PV-PIED"])
    b, tb = S.simulate(S.BY_ID["PV-PIED"])
    pd.testing.assert_series_equal(a["power_kw"], b["power_kw"])
    assert a["is_simulated"].all()
    assert len(ta) >= 6 and (ta["i1"] > ta["i0"]).all()
    # windows never overlap
    tt = ta.sort_values("i0")
    assert (tt["i0"].to_numpy()[1:] >= tt["i1"].to_numpy()[:-1]).all()
    # an inverter trip really zeroes output
    trip = ta[ta["fault"] == "inverter_trip"].iloc[0]
    assert a["power_kw"].iloc[int(trip.i0):int(trip.i1)].max() == 0
    clean, tc = S.simulate(S.BY_ID["PV-PIED"], with_faults=False)
    assert tc.empty and clean["power_kw"].sum() > a["power_kw"].sum()
