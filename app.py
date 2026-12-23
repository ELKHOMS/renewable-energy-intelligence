"""EnergyIQ dashboard: streamlit run app.py"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from energyiq import country, forecast, kpis, reports, service
from energyiq import stations as S
from energyiq.config import SOURCES

warnings.simplefilter("ignore")
st.set_page_config(page_title="EnergyIQ", page_icon="☀️", layout="wide")

COLORS = {"solar": "#f2a900", "wind": "#2b8cbe", "expected": "#7f7f7f", "load": "#c0392b"}


@st.cache_data(show_spinner="Analysing station...")
def analysis(sid: str) -> dict:
    r = service.analyze_station(sid)
    return {k: v for k, v in r.items() if k != "station"}


@st.cache_data(show_spinner="Back-testing forecasts...")
def fc_backtest(sid: str, with_weather: bool):
    stn = S.BY_ID[sid]
    return forecast.backtest(S.readings(sid), stn.kind, stn.rated_kw, with_weather=with_weather)


@st.cache_data
def site_load(sid: str) -> pd.Series:
    return S.site_load(S.BY_ID[sid])


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


st.title("☀️ EnergyIQ: renewable energy intelligence")
st.info(
    "**Data in this demo.** Weather: **real** NREL TMY3 typical-year data for Greensboro (NC) and Sand Point (AK). "
    "Turbine power curves: **real** manufacturer curves (OpenEnergy Database via windpowerlib). "
    "Country trends: **real** Our World in Data (CC BY 4.0). "
    "The four plants, their meter readings, the faults and the site loads are **simulated** from that weather. "
    "No live plant is connected.", icon="ℹ️")

tabs = st.tabs(["Overview", "Station performance", "Weather & performance", "Production vs consumption", "Anomalies",
                "Forecast", "Country trends (real)", "Your data", "Reports & sources"])
ids = [s.station_id for s in S.STATIONS]
names = {s.station_id: s.name for s in S.STATIONS}

# ---------------- Overview ----------------
with tabs[0]:
    rows = [analysis(i)["kpis"] for i in ids]
    k = pd.DataFrame(rows)
    num = k.columns.difference(["station_id", "name", "kind"])
    k[num] = k[num].astype(float)
    c = st.columns(4)
    c[0].metric("Stations", f"{len(ids)} (2 solar, 2 wind)")
    c[1].metric("Energy, one year", f"{k['energy_mwh'].sum():,.0f} MWh")
    c[2].metric("Installed", f"{k['rated_mw'].sum():.1f} MW")
    c[3].metric("Anomalies flagged", f"{sum(len(analysis(i)['events']) for i in ids)}")
    left, right = st.columns(2)
    fig = px.bar(k, x="name", y="capacity_factor", color="kind", color_discrete_map=COLORS, text_auto=".1%",
                 title="Capacity factor by station")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None, legend_title=None)
    left.plotly_chart(fig, use_container_width=True)
    m = pd.concat([analysis(i)["readings"].assign(name=names[i]) for i in ids])
    mm = m.groupby([m["ts"].dt.to_period("M").astype(str), "name"])["power_kw"].sum().div(1000).reset_index()
    fig = px.line(mm, x="ts", y="power_kw", color="name", markers=True, title="Monthly energy (MWh)")
    fig.update_layout(xaxis_title=None, yaxis_title="MWh", legend_title=None)
    right.plotly_chart(fig, use_container_width=True)
    show = k[["name", "kind", "rated_mw", "energy_mwh", "capacity_factor", "availability", "vs_design_pct",
              "specific_yield_kwh_per_kwp", "performance_ratio", "mean_wind_hub_ms"]]
    st.dataframe(show.style.format({"rated_mw": "{:.1f}", "energy_mwh": "{:,.0f}", "capacity_factor": "{:.1%}",
                                    "availability": "{:.1%}", "vs_design_pct": "{:+.1f}%", "specific_yield_kwh_per_kwp": "{:,.0f}",
                                    "performance_ratio": "{:.2f}", "mean_wind_hub_ms": "{:.1f}"}, na_rep="–"),
                 hide_index=True, use_container_width=True)
    st.caption("vs design = measured energy compared with the design model (+ = better than designed). Performance ratio "
               "= specific yield / plane-of-array irradiation. Availability = share of hours with resource in which the plant produced.")

# ---------------- Station performance ----------------
with tabs[1]:
    sid = st.selectbox("Station", ids, format_func=names.get, key="perf_station")
    stn = S.BY_ID[sid]
    a = analysis(sid)
    kk = a["kpis"]
    c = st.columns(5)
    c[0].metric("Energy", f"{kk['energy_mwh']:,.0f} MWh")
    c[1].metric("Capacity factor", pct(kk["capacity_factor"]))
    c[2].metric("Availability", pct(kk.get("availability")))
    if stn.kind == "solar":
        c[3].metric("Performance ratio", f"{kk['performance_ratio']:.2f}")
        c[4].metric("Specific yield", f"{kk['specific_yield_kwh_per_kwp']:,.0f} kWh/kWp")
    else:
        c[3].metric("Mean wind at hub", f"{kk['mean_wind_hub_ms']:.1f} m/s")
        c[4].metric("Full-load hours", f"{kk['full_load_hours']:,.0f} h")
    d = a["readings"]
    daily = d.groupby(d["ts"].dt.date).agg(measured=("power_kw", "sum"), design=("expected_kw", "sum")).div(1000).reset_index()
    fig = go.Figure()
    fig.add_bar(x=daily["ts"], y=daily["measured"], name="measured", marker_color=COLORS[stn.kind])
    fig.add_scatter(x=daily["ts"], y=daily["design"], name="design model", line=dict(color=COLORS["expected"], width=1))
    fig.update_layout(title="Daily energy (MWh): measured vs design model", xaxis_title=None, yaxis_title="MWh", height=380)
    st.plotly_chart(fig, use_container_width=True)
    mon = a["monthly"]
    st.dataframe(mon.style.format({"energy_mwh": "{:,.0f}", "capacity_factor": "{:.1%}", "availability": "{:.1%}",
                                   "vs_design_pct": "{:+.1f}%", "performance_ratio": "{:.2f}", "poa_kwh_m2": "{:.0f}",
                                   "mean_wind_hub_ms": "{:.1f}"}, na_rep="–"), hide_index=True, use_container_width=True)

# ---------------- Weather & performance ----------------
with tabs[2]:
    sid = st.selectbox("Station", ids, format_func=names.get, key="wx_station")
    stn = S.BY_ID[sid]
    d = analysis(sid)["readings"]
    if stn.kind == "solar":
        left, right = st.columns(2)
        resp = kpis.solar_irradiance_response(d, stn)
        fig = px.line(resp, x="poa_bin", y="output_pct_dc", markers=True,
                      title="Output vs irradiance on the panels (median per 50 W/m² bin)")
        fig.update_layout(xaxis_title="plane-of-array irradiance (W/m²)", yaxis_title="AC output, % of DC rating")
        left.plotly_chart(fig, use_container_width=True)
        hi = d[(d["poa"] > 600) & (d["power_kw"] < 0.97 * stn.rated_kw) & (d["power_kw"] > 0.05 * stn.rated_kw)]
        yy = hi["power_kw"] / hi["poa"]
        fig = px.scatter(x=hi["t_cell"], y=yy, opacity=0.3, title="Output per unit irradiance vs module temperature (sunny hours)")
        if len(hi) > 10:
            a_, b_ = np.polyfit(hi["t_cell"], yy, 1)
            xs = np.linspace(hi["t_cell"].min(), hi["t_cell"].max(), 20)
            fig.add_scatter(x=xs, y=a_ * xs + b_, name="fitted line", line=dict(color="black"))
        fig.update_layout(xaxis_title="module temperature (°C)", yaxis_title="kW per W/m²", showlegend=False)
        right.plotly_chart(fig, use_container_width=True)
        tc = kpis.temperature_coefficient(d, stn)
        st.write(f"Estimated temperature coefficient from the data: **{100 * tc['gamma_per_c']:.2f}% per °C** "
                 f"(design value −0.37%/°C, {tc['hours']} sunny hours). Hotter panels make less power; this estimate "
                 "is rough because angle-of-incidence effects also change with temperature over the day.")
    else:
        pc = kpis.empirical_power_curve(d, stn, S.curve(stn.turbine))
        fig = go.Figure()
        fig.add_scatter(x=pc["v_bin"], y=pc["measured_kw"], mode="lines+markers", name="measured (median)",
                        line=dict(color=COLORS["wind"]))
        fig.add_scatter(x=pc["v_bin"], y=pc["manufacturer_kw"], name=f"manufacturer {stn.turbine} × {stn.n_turbines}",
                        line=dict(color=COLORS["expected"], dash="dash"))
        fig.update_layout(title="Farm power curve: measured vs manufacturer", xaxis_title="wind speed at hub height (m/s)",
                          yaxis_title="kW", height=420)
        st.plotly_chart(fig, use_container_width=True)
        bc = kpis.wind_by_condition(d)
        fig = px.line(bc, x="hour", y="power_kw", color="season", title="Average output by hour of day and season")
        fig.update_layout(yaxis_title="kW")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Hub-height wind is extrapolated from 10 m readings with a fixed shear exponent (0.14). The simulated plant "
                   "sees stronger shear at night, so the measured curve sits apart from the brochure curve: a real effect that "
                   "a fixed-shear model misses.")

# ---------------- Production vs consumption ----------------
with tabs[3]:
    site = st.radio("Site", ["greensboro", "sandpoint"], format_func=lambda s: S.sites()[s]["name"], horizontal=True)
    sol = next(s for s in S.STATIONS if s.site == site and s.kind == "solar")
    win = next(s for s in S.STATIONS if s.site == site and s.kind == "wind")
    load = site_load(sol.station_id)
    p_s = analysis(sol.station_id)["readings"]["power_kw"]
    p_w = analysis(win.station_id)["readings"]["power_kw"]
    scale = st.slider("Wind farm share used by this site", 0.0, 1.0, 0.1, 0.05,
                      help="A large wind farm sells most of its output; this sets how much of it serves the site.")
    combos = {"solar only": p_s, "wind share only": p_w * scale, "solar + wind share": p_s + p_w * scale}
    res = pd.DataFrame({k: kpis.production_vs_consumption(v, load) for k, v in combos.items()}).T
    st.dataframe(res[["production_mwh", "consumption_mwh", "self_consumption_pct", "self_sufficiency_pct", "hours_fully_covered_pct"]]
                 .style.format("{:,.1f}"), use_container_width=True)
    comp = kpis.complementarity(p_s, p_w)
    st.write(f"Solar and wind at this site: hourly correlation **{comp['hourly_correlation']:+.2f}**, monthly "
             f"**{comp['monthly_correlation']:+.2f}**. A negative monthly value means wind tends to be strong in the months "
             "when sun is weak, so together they cover more of the year.")
    ts = analysis(sol.station_id)["readings"]["ts"]
    wk = pd.DataFrame({"ts": ts, "consumption": load, "solar": p_s, "wind share": p_w * scale})
    wk = wk.groupby(wk["ts"].dt.to_period("W").dt.start_time)[["consumption", "solar", "wind share"]].sum().div(1000).reset_index()
    fig = go.Figure()
    fig.add_bar(x=wk["ts"], y=wk["solar"], name="solar", marker_color=COLORS["solar"])
    fig.add_bar(x=wk["ts"], y=wk["wind share"], name="wind share", marker_color=COLORS["wind"])
    fig.add_scatter(x=wk["ts"], y=wk["consumption"], name="site consumption", line=dict(color=COLORS["load"]))
    fig.update_layout(barmode="stack", title="Weekly production vs site consumption (MWh)", yaxis_title="MWh", height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The site load is simulated: a business-hours profile with weekend dip and heating/cooling from the real temperature.")

# ---------------- Anomalies ----------------
with tabs[4]:
    sid = st.selectbox("Station", ids, index=3, format_func=names.get, key="anom_station")
    stn = S.BY_ID[sid]
    a = analysis(sid)
    st.markdown(f"**Expected-output model chosen:** {a['expected_model']} (lowest median error over all producing hours; "
                "no fault labels are used to choose).")
    st.dataframe(a["model_choice"].style.format({"median_abs_err_pct": "{:.2f}%"}), hide_index=True)
    ev = a["events"]
    e = a["evaluation"]
    c = st.columns(4)
    c[0].metric("Anomalies flagged", len(ev))
    c[1].metric("Injected faults found", f"{e['found']} of {e['faults']}")
    c[2].metric("Flags that were real faults", pct(e["precision"], 0))
    c[3].metric("Fault energy covered", pct(e["impact_weighted_recall"], 0))
    d = a["readings"].assign(expected=a["expected"].to_numpy())
    dd = d.groupby(d["ts"].dt.normalize())[["expected", "power_kw"]].sum().div(1000).reset_index()
    fig = go.Figure()
    fig.add_scatter(x=dd["ts"], y=dd["expected"], name="expected", line=dict(color=COLORS["expected"], width=1))
    fig.add_scatter(x=dd["ts"], y=dd["power_kw"], name="measured", line=dict(color=COLORS[stn.kind], width=1.5))
    for _, r in ev.iterrows():
        fig.add_vrect(x0=r["start"], x1=r["end"], fillcolor="red", opacity=0.15, line_width=0)
    for _, r in a["truth"].iterrows():
        fig.add_vrect(x0=r["start"], x1=r["end"], fillcolor="black", opacity=0.0, line=dict(color="black", width=1, dash="dot"))
    fig.update_layout(title="Daily energy, measured vs expected (red = flagged, dotted outline = injected fault)",
                      yaxis_title="MWh per day", height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(ev.drop(columns=["i0", "i1"]).style.format({"energy_gap_kwh": "{:,.0f}"}), hide_index=True, use_container_width=True)
    st.markdown("**Scored against the injected faults** (only faults with a visible effect count):")
    st.dataframe(e["per_type"], hide_index=True)
    st.caption("The faults are known because they were injected into simulated data. On real plants, flagged events "
               "need a person to confirm them; the database keeps a review status for each anomaly.")

# ---------------- Forecast ----------------
with tabs[5]:
    sid = st.selectbox("Station", ids, format_func=names.get, key="fc_station")
    stn = S.BY_ID[sid]
    score, P = fc_backtest(sid, False)
    score_w, Pw = fc_backtest(sid, True)
    st.markdown("**Day-ahead back-test** (every third day from April to December, forecast at midnight from data before it). "
                "Skill = 1 − RMSE / RMSE of persistence.")
    left, right = st.columns(2)
    left.markdown("Without a weather forecast (what you can do with this data alone)")
    left.dataframe(score.style.format({"nmae_pct": "{:.1f}%", "nrmse_pct": "{:.1f}%", "skill_vs_persistence": "{:+.0%}"}),
                   hide_index=True)
    right.markdown("With the day's actual weather (upper bound for a perfect weather forecast)")
    right.dataframe(score_w.tail(1).style.format({"nmae_pct": "{:.1f}%", "nrmse_pct": "{:.1f}%", "skill_vs_persistence": "{:+.0%}"}),
                    hide_index=True)
    days = sorted(P["ts"].dt.date.unique())
    day = st.select_slider("Day to plot", options=days, value=days[len(days) // 2])
    pp = P[P["ts"].dt.date == day].merge(Pw[["ts", "gradient_boosting"]].rename(columns={"gradient_boosting": "with weather"}), on="ts")
    fig = go.Figure()
    fig.add_scatter(x=pp["ts"], y=pp["actual"], name="actual", line=dict(color="black", width=3))
    for m in ("persistence", "recent_profile", "gradient_boosting", "with weather"):
        fig.add_scatter(x=pp["ts"], y=pp[m], name=m, line=dict(dash="dot" if m == "with weather" else None))
    fig.update_layout(title=f"{day}: forecasts vs actual", yaxis_title="kW", height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Honest finding: without a weather forecast, a gradient-boosting model barely beats simple profiles, "
               "because tomorrow's clouds and wind are not in yesterday's data. The value is in the weather forecast: "
               "connecting a numerical weather forecast would move results toward the right-hand table.")

# ---------------- Country trends ----------------
with tabs[6]:
    names_c = country.countries()
    cn = st.selectbox("Country", names_c, index=names_c.index("Egypt") if "Egypt" in names_c else 0)
    prof = country.profile(cn)
    left, right = st.columns(2)
    long = prof.melt(id_vars="year", value_vars=["solar_electricity", "wind_electricity"], var_name="source", value_name="TWh")
    long["source"] = long["source"].str.replace("_electricity", "")
    fig = px.line(long, x="year", y="TWh", color="source", color_discrete_map=COLORS, markers=True,
                  title=f"{cn}: electricity from solar and wind (TWh)")
    left.plotly_chart(fig, use_container_width=True)
    cov = country.demand_coverage(cn)
    fig = px.area(cov, x="year", y="share_of_demand_pct", title=f"{cn}: solar + wind as % of electricity demand")
    fig.update_layout(yaxis_title="%")
    right.plotly_chart(fig, use_container_width=True)
    col = st.radio("Forecast", ["solar_electricity", "wind_electricity"], horizontal=True,
                   format_func=lambda c: c.replace("_electricity", ""))
    try:
        fc, sc = forecast.annual_forecast(country.series(cn, col))
        hist = country.series(cn, col).reset_index()
        fig = go.Figure()
        fig.add_scatter(x=hist["year"], y=hist[col], name="actual", mode="lines+markers")
        fig.add_scatter(x=fc["year"], y=fc["forecast"], name=f"forecast ({fc['method'].iloc[0]})", mode="lines+markers",
                        line=dict(dash="dash"))
        fig.add_scatter(x=list(fc["year"]) + list(fc["year"][::-1]), y=list(fc["high"]) + list(fc["low"][::-1]),
                        fill="toself", line=dict(width=0), name="range from back-test errors", opacity=0.2)
        fig.update_layout(title="Annual forecast (TWh)", height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sc.style.format({"median_abs_pct_error": "{:.0%}"}), hide_index=True)
        st.caption("Method chosen by a 2-years-ahead back-test. National build-out comes in steps (one big park can double a "
                   "country's output), so these ranges are wide on purpose. The latest year in the source may be preliminary.")
    except (KeyError, ValueError) as err:
        st.warning(f"Not enough data to forecast: {err}")
    k1, k2, k3 = st.columns(3)
    s_solar = country.series(cn, "solar_electricity") if prof["solar_electricity"].notna().any() else pd.Series(dtype=float)
    k1.metric("Latest year", int(prof["year"].max()))
    k2.metric("Solar growth, last 5 years", pct(country.growth(s_solar)) + " / yr" if len(s_solar) else "n/a")
    k3.metric("Solar + wind share of generation",
              f"{(prof['solar_share_elec'].fillna(0) + prof['wind_share_elec'].fillna(0)).iloc[-1]:.1f}%")
    st.markdown("**Leaders by solar + wind share of electricity** (countries generating at least 10 TWh)")
    st.dataframe(country.leaderboard().head(15).style.format(precision=1), hide_index=True, use_container_width=True)
    st.caption("Source: Our World in Data energy dataset (Ember, Energy Institute Statistical Review), CC BY 4.0.")

# ---------------- Your data ----------------
with tabs[7]:
    st.markdown("Upload hourly readings for your own plant. Solar needs `ts, power_kw, ghi` (optional `dni, dhi, temp_c`); "
                "wind needs `ts, power_kw, wind_ms` (optional `temp_c, pressure_hpa`). At least 60 days.")
    c = st.columns(5)
    kind = c[0].selectbox("Plant type", ["solar", "wind"])
    rated = c[1].number_input("Rated power (kW)", min_value=0.0, value=1000.0, step=100.0)
    lat = c[2].number_input("Latitude (optional)", value=0.0, format="%.3f")
    lon = c[3].number_input("Longitude (optional)", value=0.0, format="%.3f")
    tz = c[4].number_input("UTC offset of timestamps", value=0.0, step=1.0)
    up = st.file_uploader("CSV file", type=["csv"])
    sample = S.readings("PV-PIED")[["ts", "power_kw", "ghi", "dni", "dhi", "temp_c"]]
    st.download_button("Download an example file (simulated solar plant)", sample.to_csv(index=False).encode(),
                       "example_solar_plant.csv", "text/csv")
    if up is not None:
        try:
            have_loc = not (lat == 0.0 and lon == 0.0)
            r = service.analyze_upload(pd.read_csv(up), kind, rated, lat if have_loc else None, lon if have_loc else None,
                                       tz if have_loc else None)
            for n in r["notes"]:
                st.warning(n)
            s = r["summary"]
            m = st.columns(3)
            m[0].metric("Hours", f"{s['hours']:,}")
            m[1].metric("Energy", f"{s['energy_mwh']:,.0f} MWh")
            m[2].metric("Capacity factor", pct(s["capacity_factor"]))
            d = r["readings"]
            fig = go.Figure()
            fig.add_scatter(x=d["ts"], y=d["expected_ml_kw"], name="expected (learned)", line=dict(color=COLORS["expected"], width=1))
            fig.add_scatter(x=d["ts"], y=d["power_kw"], name="measured", line=dict(width=1))
            for _, e_ in r["events"].iterrows():
                fig.add_vrect(x0=e_["start"], x1=e_["end"], fillcolor="red", opacity=0.15, line_width=0)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(r["events"].drop(columns=["i0", "i1"]), hide_index=True, use_container_width=True)
        except ValueError as err:
            st.error(str(err))

# ---------------- Reports & sources ----------------
with tabs[8]:
    c = st.columns(2)
    if c[0].button("Build Excel report"):
        c[0].download_button("Download Excel", reports.excel_report(), "energyiq_report.xlsx")
    if c[1].button("Build HTML report"):
        c[1].download_button("Download HTML", reports.html_report().encode(), "energyiq_report.html", "text/html")
    st.markdown("### Data sources")
    st.dataframe(pd.DataFrame([{"input": k, "title": v["title"], "licence": v["licence"], "url": v["url"]}
                               for k, v in SOURCES.items()]), hide_index=True, use_container_width=True)
    st.markdown("""
### Limitations
- **Simulated plants.** Readings come from physics models driven by real weather, plus noise, plant-to-model mismatch and
  injected faults. They show the method; they are not measurements from a real plant.
- **Typical-year weather.** TMY3 stitches months from different real years (1976-2005) into one typical year, placed here on 2025.
- **Detection scores are optimistic for solar**: the simulated solar plant differs from the design model only in a few
  parameters. Real plants add sensor errors and shading, so expect more false alarms.
- **Hub-height wind** comes from 10 m readings with an assumed shear; real projects use mast or lidar data.
- **Forecasts** use no weather forecast; the "with weather" column is an upper bound, not an achievable score.
- **Country data** is annual and the latest year can be preliminary.
""")
