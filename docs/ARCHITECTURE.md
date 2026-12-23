# Architecture

```
 public sources (downloaded by `prepare-data`)                processed copies shipped in data/sample/
 ─────────────────────────────────────────────                ─────────────────────────────────────────
 NREL TMY3 (pvlib repo) ──► sources.parse_tmy3 ───────────►  weather_*_tmy3.csv + sites.json
 windpowerlib oedb curves ─► sources.curves_subset ─────────►  turbine_power_curves.csv
 OWID energy CSV ─────────► sources.owid_subset ───────────►  owid_energy_subset.csv

 weather ──► solar.pv_output / wind.wind_output ──► design-model expectation (expected_kw)
        └──► stations._true_plant_output (different parameters, AR(1) noise, degradation)
                    └──► + injected faults (ground truth table) ──► simulated readings (power_kw)

 readings ──► kpis (KPIs, monthly, weather relationships, production vs consumption)
          ──► anomaly.choose_expected ──► anomaly.detect ──► events ──► anomaly.evaluate (vs ground truth)
          ──► forecast.backtest / next_day
 OWID ─────► country (profiles, leaderboard, coverage) ──► forecast.annual_forecast

 service.analyze_station  ◄── used by app.py (Streamlit), api.py (FastAPI), cli.py, reports.py
 db.py: stations / readings / anomalies tables, monthly KPI SQL, anomaly review status
```

## Key decisions

**Physics before machine learning.** Expected output starts from a transparent model: solar geometry, plane-of-array
irradiance, cell temperature and inverter limits for PV; hub-height wind, air density and a manufacturer curve for wind.
Machine learning is added where physics is weak, and the choice between them is made per plant without fault labels
(lowest median absolute error over all producing hours; the median ignores the few hours a fault distorts).

**Learned models never see the month they judge.** The gradient-boosting expectation is predicted out-of-fold by
calendar month and trained with absolute-error loss, so a fault inside a month cannot be learned as normal behaviour.

**Detectors match how faults look.**

| Detector | Rule | Catches |
|---|---|---|
| outage | expected ≥ 10% of rating and measured ≤ 1%, for 2+ hours (pieces split by night merged) | inverter trips, farm stops |
| flat output | identical readings for 4+ hours while producing; "capped" if expected stays 15% above the value | stuck sensors, curtailment |
| underperformance | a day's measured / expected ratio more than 4 robust standard deviations below the plant's normal ratio and at least 4 points lower; consecutive days merged | string outages, soiling, a turbine down, yaw error |
| icing suspected | underperformance on a wind farm with mean temperature below 1 °C and a loss above 25% | icing |

**Scoring that cannot flatter itself.** Only faults that left a visible effect (at least half an hour at rated power of
difference) count for recall; every flagged event counts for precision; recall is also weighted by the energy each
fault affected.

**Forecasts separated by what they know.** The day-ahead back-test only uses data before each midnight. The "with
weather" run feeds the actual weather of the forecast day; it is reported as an upper bound in its own table.

## Simulated plant vs design model

| | Design model (what the analyst assumes) | Simulated plant (what "really" happens) |
|---|---|---|
| PV tilt | as built | +3° |
| PV temperature coefficient | −0.37 %/°C | −0.45 %/°C |
| PV losses | 14% | 16%, plus 0.6% degradation over the year |
| Wind shear exponent | 0.14 fixed | 0.10 afternoon to 0.24 night |
| Turbine curve | manufacturer | 3% below manufacturer |
| Noise | none | AR(1) multiplicative, 2.5% (PV) / 6% (wind) |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ENERGYIQ_DB` | `sqlite:///data/energyiq.db` | SQLAlchemy URL for `load-db` |
