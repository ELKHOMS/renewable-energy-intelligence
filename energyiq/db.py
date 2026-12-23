"""Relational storage: stations, hourly readings, detected anomalies; SQL for monthly KPIs."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Boolean, CheckConstraint, Column, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, create_engine, text

meta = MetaData()

stations_t = Table(
    "stations", meta,
    Column("station_id", String(20), primary_key=True),
    Column("name", String(100), nullable=False),
    Column("kind", String(10), nullable=False),
    Column("site", String(40), nullable=False),
    Column("rated_kw", Float, nullable=False),
    Column("is_simulated", Boolean, nullable=False),
    CheckConstraint("kind IN ('solar', 'wind')", name="ck_kind"),
    CheckConstraint("rated_kw > 0", name="ck_rated"),
)

readings_t = Table(
    "readings", meta,
    Column("station_id", String(20), ForeignKey("stations.station_id"), primary_key=True),
    Column("ts", DateTime, primary_key=True),
    Column("power_kw", Float, nullable=False),
    Column("expected_kw", Float),
    Column("ghi", Float), Column("temp_c", Float), Column("wind_ms", Float),
    CheckConstraint("power_kw >= 0", name="ck_power"),
)

anomalies_t = Table(
    "anomalies", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("station_id", String(20), ForeignKey("stations.station_id"), nullable=False),
    Column("type", String(30), nullable=False),
    Column("start", DateTime, nullable=False),
    Column("end", DateTime, nullable=False),
    Column("energy_gap_kwh", Float),
    Column("evidence", String(200)),
    Column("status", String(20), nullable=False, default="open"),
    CheckConstraint("status IN ('open', 'confirmed', 'dismissed')", name="ck_status"),
)


def make_engine(url: str):
    eng = create_engine(url, future=True)
    meta.create_all(eng)
    return eng


def load_station(eng, st, df: pd.DataFrame) -> None:
    with eng.begin() as c:
        c.execute(readings_t.delete().where(readings_t.c.station_id == st.station_id))
        c.execute(anomalies_t.delete().where(anomalies_t.c.station_id == st.station_id))
        c.execute(stations_t.delete().where(stations_t.c.station_id == st.station_id))
        c.execute(stations_t.insert(), [{"station_id": st.station_id, "name": st.name, "kind": st.kind, "site": st.site,
                                         "rated_kw": st.rated_kw, "is_simulated": bool(df.get("is_simulated", pd.Series([True])).iloc[0])}])
        cols = ["ts", "power_kw", "expected_kw", "ghi", "temp_c", "wind_ms"]
        rec = df[[c for c in cols if c in df]].copy()
        rec["station_id"] = st.station_id
        rec = rec.astype(object).where(rec.notna(), None)
        rec["ts"] = pd.to_datetime(df["ts"]).dt.to_pydatetime()
        c.execute(readings_t.insert(), rec.to_dict("records"))


def save_anomalies(eng, station_id: str, events: pd.DataFrame) -> int:
    if events.empty:
        return 0
    rows = [{"station_id": station_id, "type": e["type"], "start": pd.Timestamp(e["start"]).to_pydatetime(),
             "end": pd.Timestamp(e["end"]).to_pydatetime(), "energy_gap_kwh": float(e["energy_gap_kwh"]),
             "evidence": str(e["evidence"])[:200], "status": "open"} for _, e in events.iterrows()]
    with eng.begin() as c:
        c.execute(anomalies_t.insert(), rows)
    return len(rows)


def set_status(eng, anomaly_id: int, status: str) -> None:
    if status not in ("open", "confirmed", "dismissed"):
        raise ValueError("status must be open, confirmed or dismissed")
    with eng.begin() as c:
        n = c.execute(anomalies_t.update().where(anomalies_t.c.id == anomaly_id).values(status=status)).rowcount
    if n == 0:
        raise KeyError(f"No anomaly {anomaly_id}")


MONTHLY_KPI_SQL = """
SELECT r.station_id,
       strftime('%Y-%m', r.ts)                         AS month,
       ROUND(SUM(r.power_kw) / 1000.0, 1)              AS energy_mwh,
       ROUND(SUM(r.power_kw) / (s.rated_kw * COUNT(*)), 4) AS capacity_factor,
       ROUND(100.0 * (SUM(r.power_kw) / NULLIF(SUM(r.expected_kw), 0) - 1), 1) AS vs_design_pct
FROM readings r JOIN stations s USING (station_id)
GROUP BY r.station_id, month
ORDER BY r.station_id, month
"""

ANOMALY_SUMMARY_SQL = """
SELECT station_id, type, COUNT(*) AS events,
       ROUND(SUM(energy_gap_kwh) / 1000.0, 1) AS energy_gap_mwh,
       SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS still_open
FROM anomalies
GROUP BY station_id, type
ORDER BY energy_gap_mwh DESC
"""


def query(eng, sql: str) -> pd.DataFrame:
    with eng.connect() as c:
        return pd.read_sql(text(sql), c)
