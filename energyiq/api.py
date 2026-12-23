"""REST API (FastAPI)."""

from __future__ import annotations

import math

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from energyiq import country, forecast, service
from energyiq import stations as S

app = FastAPI(title="EnergyIQ API", version="1.0.0",
              description="Renewable energy analytics. Station data is simulated from real weather; country data is real (OWID).")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if hasattr(obj, "item"):
        return _clean(obj.item())
    return obj


def _station(sid: str):
    if sid not in S.BY_ID:
        raise HTTPException(404, f"Unknown station {sid}. Known: {', '.join(S.BY_ID)}")
    return S.BY_ID[sid]


@app.get("/health")
def health():
    return {"status": "ok", "stations": list(S.BY_ID)}


@app.get("/stations")
def list_stations():
    return _clean(S.station_table().assign(is_simulated=True).to_dict("records"))


@app.get("/stations/{sid}/kpis")
def station_kpis(sid: str):
    _station(sid)
    r = service.analyze_station(sid)
    return _clean({"kpis": r["kpis"], "monthly": r["monthly"].to_dict("records"), "is_simulated": True})


@app.get("/stations/{sid}/anomalies")
def station_anomalies(sid: str):
    _station(sid)
    r = service.analyze_station(sid)
    ev = r["evaluation"]
    return _clean({"expected_model": r["expected_model"],
                   "events": r["events"].drop(columns=["i0", "i1"]).to_dict("records"),
                   "evaluation_vs_injected_faults": {k: v for k, v in ev.items() if k != "per_type"}})


@app.get("/stations/{sid}/forecast")
def station_forecast(sid: str):
    st = _station(sid)
    f = forecast.next_day(S.readings(sid), st.kind, st.rated_kw)
    return _clean({"note": "Day-ahead forecast without a weather forecast (lags and astronomy only).",
                   "hours": f.to_dict("records")})


@app.get("/countries/{name}")
def country_profile(name: str, column: str = Query("solar_electricity", pattern="^(solar|wind)_electricity$")):
    try:
        prof = country.profile(name)
        if prof.empty:
            raise KeyError(name)
        fc, score = forecast.annual_forecast(country.series(name, column))
    except (KeyError, ValueError) as e:
        raise HTTPException(404, str(e)) from e
    return _clean({"country": name, "source": "Our World in Data (CC BY 4.0)", "history": prof.to_dict("records"),
                   "forecast": fc.to_dict("records"), "backtest": score.to_dict("records")})
