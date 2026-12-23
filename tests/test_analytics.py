import numpy as np
import pandas as pd
import pytest

from energyiq import anomaly, country, forecast, kpis
from energyiq import stations as S


def test_kpis_definitions(solar_analysis, wind_analysis):
    k = solar_analysis["kpis"]
    st = S.BY_ID["PV-ALEU"]
    d = solar_analysis["readings"]
    assert k["energy_mwh"] == pytest.approx(d["power_kw"].sum() / 1000)
    assert k["capacity_factor"] == pytest.approx(d["power_kw"].sum() / (st.rated_kw * len(d)))
    assert k["performance_ratio"] == pytest.approx((d["power_kw"].sum() / st.dc_kw) / (d["poa"].sum() / 1000))
    assert 0.6 < k["performance_ratio"] < 0.9 and 0.9 < k["availability"] <= 1
    kw = wind_analysis["kpis"]
    assert kw["capacity_factor"] > k["capacity_factor"]  # windy Aleutian site, weak Alaskan sun
    m = solar_analysis["monthly"]
    assert len(m) == 12 and m["energy_mwh"].sum() == pytest.approx(k["energy_mwh"])


def test_production_vs_consumption_balances():
    prod = pd.Series([0, 50, 120, 30.0])
    load = pd.Series([40, 40, 40, 40.0])
    r = kpis.production_vs_consumption(prod, load)
    assert r["self_consumed_mwh"] * 1000 == pytest.approx(0 + 40 + 40 + 30)
    assert r["exported_mwh"] * 1000 == pytest.approx(10 + 80)
    assert r["imported_mwh"] * 1000 == pytest.approx(40 + 0 + 0 + 10)
    assert r["self_sufficiency_pct"] == pytest.approx(100 * 110 / 160)
    assert r["hours_fully_covered_pct"] == pytest.approx(50)


def test_empirical_power_curve_and_temperature_coefficient(solar_analysis, wind_analysis):
    st = S.BY_ID["WT-ALEU"]
    pc = kpis.empirical_power_curve(wind_analysis["readings"], st, S.curve(st.turbine))
    hi = pc[(pc["v_bin"] > 13) & (pc["v_bin"] < 19)]  # rated region (above ~24 m/s the turbines cut out)
    assert hi["measured_kw"].median() > 0.8 * st.rated_kw
    assert pc.loc[pc["v_bin"] < 2.5, "measured_kw"].max() < 0.05 * st.rated_kw
    tc = kpis.temperature_coefficient(solar_analysis["readings"], S.BY_ID["PV-ALEU"])
    assert -0.009 < tc["gamma_per_c"] < -0.002  # negative, in the range of real silicon modules


def test_detectors_on_handmade_series():
    ts = pd.Series(pd.date_range("2025-01-01", periods=24 * 60, freq="h"))
    hour = ts.dt.hour
    exp = pd.Series(np.where((hour >= 7) & (hour <= 17), 800.0, 0.0))
    p = exp * 0.97 + np.random.default_rng(0).normal(0, 5, len(ts)).clip(-5, 5) * (exp > 0)
    p.iloc[24 * 10 + 7:24 * 10 + 17] = 0.0  # outage
    p.iloc[24 * 20 + 8:24 * 20 + 14] = 123.0  # stuck reading
    p.iloc[24 * 30:24 * 36] *= 0.7  # 6 days of -30%
    df = pd.DataFrame({"ts": ts, "power_kw": p.clip(lower=0)})
    ev = anomaly.detect(df, exp, 1000, "solar")
    types = set(ev["type"])
    assert {"outage", "underperformance"} <= types
    assert ({"stuck_reading", "capped_output"} & types)
    out = ev[ev["type"] == "outage"].iloc[0]
    assert out["start"] == pd.Timestamp("2025-01-11 07:00")
    under = ev[ev["type"] == "underperformance"]
    assert under["start"].min() == pd.Timestamp("2025-01-31")
    assert len(ev) <= 4  # no false alarms on the clean days


def test_detection_scored_against_injected_faults(solar_analysis, wind_analysis):
    for a in (solar_analysis, wind_analysis):
        e = a["evaluation"]
        assert e["faults"] >= 5
        assert e["recall"] >= 0.7 and e["precision"] >= 0.8
    # wind: the learned model must beat fixed-shear physics (the simulated plant has time-varying shear)
    choice = wind_analysis["model_choice"].set_index("model")["median_abs_err_pct"]
    assert choice["gradient boosting on weather"] < choice["physics, calibrated"]


def test_evaluate_counts_overlaps():
    truth = pd.DataFrame({"fault": ["a", "b", "c"], "i0": [10, 100, 300], "i1": [20, 150, 310],
                          "impact_kwh": [10.0, 30.0, 60.0], "detectable": [True, True, True]})
    det = pd.DataFrame({"i0": [15, 200], "i1": [18, 210]})
    r = anomaly.evaluate(det, truth)
    assert r["found"] == 1 and r["recall"] == pytest.approx(1 / 3)
    assert r["precision"] == pytest.approx(0.5)
    assert r["impact_weighted_recall"] == pytest.approx(10 / 100)


def test_forecast_backtest_no_leakage_and_weather_upper_bound():
    st = S.BY_ID["PV-ALEU"]
    d = S.readings("PV-ALEU")
    score, P = forecast.backtest(d, st.kind, st.rated_kw, start_month=10, every_n_days=10)
    assert set(score["method"]) == set(forecast.METHODS)
    # persistence for day t is exactly the reading 24 h earlier
    row = P.iloc[30]
    prev = d.loc[d["ts"] == row["ts"] - pd.Timedelta(hours=24), "power_kw"].iloc[0]
    assert row["persistence"] == pytest.approx(prev)
    score_w, _ = forecast.backtest(d, st.kind, st.rated_kw, start_month=10, every_n_days=10, with_weather=True)
    gb = score.set_index("method").loc["gradient_boosting", "nrmse_pct"]
    gbw = score_w.set_index("method").loc["gradient_boosting", "nrmse_pct"]
    assert gbw < 0.6 * gb  # knowing the weather helps a lot


def test_country_data_and_annual_forecast():
    eg = country.profile("Egypt")
    assert eg["year"].min() <= 2000 and eg["solar_electricity"].iloc[-1] > 1
    lb = country.leaderboard()
    assert lb["solar_wind_share"].is_monotonic_decreasing and (lb["electricity_generation"] >= 10).all()
    assert "World" not in set(lb["country"])
    s = pd.Series([1.0, 2, 4, 8, 16, 32, 64, 128], index=range(2015, 2023))
    fc, score = forecast.annual_forecast(s)
    assert score["method"].iloc[0] == "damped_growth"
    assert fc["year"].tolist() == [2023, 2024, 2025] and (fc["low"] <= fc["forecast"]).all()
    with pytest.raises(ValueError):
        forecast.annual_forecast(pd.Series([1.0, 2.0], index=[2020, 2021]))
