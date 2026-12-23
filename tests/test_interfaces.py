import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energyiq import db, reports, service
from energyiq import stations as S
from energyiq.api import app


def test_upload_validation_and_analysis():
    d = S.readings("PV-ALEU")[["ts", "power_kw", "ghi", "dni", "dhi", "temp_c"]].copy()
    with pytest.raises(ValueError, match="Missing column"):
        service.validate_upload(d.drop(columns=["ghi"]), "solar", 833)
    with pytest.raises(ValueError, match="rated power"):
        service.validate_upload(d, "solar", 0)
    with pytest.raises(ValueError, match="60 days"):
        service.validate_upload(d.head(100), "solar", 833)
    bad = d.copy()
    bad.loc[5, "power_kw"] = -3
    bad = pd.concat([bad, bad.iloc[[10]]])
    clean, notes = service.validate_upload(bad.rename(columns={"ts": "timestamp"}), "solar", 833)
    assert (clean["power_kw"] >= 0).all() and not clean["ts"].duplicated().any()
    assert any("negative" in n for n in notes) and any("duplicate" in n for n in notes)
    r = service.analyze_upload(d, "solar", 833, lat=55.317, lon=-160.517, tz_offset=-9)
    assert r["summary"]["hours"] == 8760 and len(r["events"]) >= 3


def test_database_and_sql(tmp_path, solar_analysis):
    eng = db.make_engine(f"sqlite:///{tmp_path / 'e.db'}")
    st = S.BY_ID["PV-ALEU"]
    db.load_station(eng, st, solar_analysis["readings"])
    n = db.save_anomalies(eng, st.station_id, solar_analysis["events"])
    m = db.query(eng, db.MONTHLY_KPI_SQL)
    assert len(m) == 12
    assert m["energy_mwh"].sum() == pytest.approx(solar_analysis["kpis"]["energy_mwh"], rel=1e-3)
    s = db.query(eng, db.ANOMALY_SUMMARY_SQL)
    assert s["events"].sum() == n and s["still_open"].sum() == n
    db.set_status(eng, 1, "confirmed")
    assert db.query(eng, db.ANOMALY_SUMMARY_SQL)["still_open"].sum() == n - 1
    with pytest.raises(ValueError):
        db.set_status(eng, 1, "done")
    with pytest.raises(KeyError):
        db.set_status(eng, 9999, "dismissed")
    # reloading replaces, never duplicates
    db.load_station(eng, st, solar_analysis["readings"])
    assert len(db.query(eng, "SELECT * FROM readings")) == 8760


def test_reports():
    x = reports.excel_report(["PV-ALEU"])
    sheets = pd.read_excel(io.BytesIO(x), sheet_name=None)
    assert {"About", "Station KPIs", "Anomalies", "Injected faults"} <= set(sheets)
    assert "SIMULATED" in sheets["About"]["note"].iloc[0]
    h = reports.html_report(["PV-ALEU"])
    assert "SIMULATED" in h and "Aleutian Solar" in h


def test_api():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert len(c.get("/stations").json()) == 4
    k = c.get("/stations/PV-ALEU/kpis").json()
    assert k["is_simulated"] and len(k["monthly"]) == 12
    a = c.get("/stations/PV-ALEU/anomalies").json()
    assert a["events"] and "recall" in a["evaluation_vs_injected_faults"]
    assert len(c.get("/stations/PV-ALEU/forecast").json()["hours"]) == 24
    assert c.get("/stations/NOPE/kpis").status_code == 404
    eg = c.get("/countries/Egypt").json()
    assert eg["source"].startswith("Our World in Data") and len(eg["forecast"]) == 3
    assert c.get("/countries/Atlantis").status_code == 404
    assert c.get("/countries/Egypt?column=coal").status_code == 422


def test_cli(capsys, tmp_path, monkeypatch):
    from energyiq import cli
    cli.main(["stations"])
    assert "SIMULATED" in capsys.readouterr().out
    cli.main(["anomalies", "PV-ALEU"])
    assert "Injected faults found" in capsys.readouterr().out
    cli.main(["report", "--out", str(tmp_path)])
    assert (tmp_path / "energyiq_report.xlsx").exists()


def test_precomputed_cache_matches_fresh_results(tmp_path, monkeypatch):
    from energyiq import anomaly
    st = S.BY_ID["PV-ALEU"]
    df = S.readings("PV-ALEU")
    fresh_model, fresh_exp, _ = anomaly.choose_expected(df, st.kind, st.rated_kw)
    c = service.cached("PV-ALEU", df)
    if c is not None:  # the shipped cache must describe exactly this data
        assert c["expected_model"] == fresh_model
        assert abs(c["expected"] - fresh_exp.to_numpy()).max() < 1e-6
    # a cache for different data is ignored
    assert service.cached("PV-ALEU", df.assign(power_kw=df["power_kw"] * 1.01)) is None
