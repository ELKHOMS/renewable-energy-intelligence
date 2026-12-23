"""Command line: python -m energyiq <command>"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(prog="energyiq", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-data", help="Download the real public inputs and rebuild data/sample")
    sub.add_parser("stations", help="List the demo stations")
    k = sub.add_parser("kpis", help="Station KPIs")
    k.add_argument("--station", default=None)
    a = sub.add_parser("anomalies", help="Detect production anomalies and score them against the injected faults")
    a.add_argument("station")
    f = sub.add_parser("forecast", help="Day-ahead back-test for a station")
    f.add_argument("station")
    f.add_argument("--with-weather", action="store_true", help="Upper bound: feed the actual weather of the day")
    c = sub.add_parser("country", help="Country solar/wind history and forecast (real OWID data)")
    c.add_argument("name")
    rep = sub.add_parser("report", help="Excel + HTML report")
    rep.add_argument("--out", type=Path, default=Path("reports"))
    sub.add_parser("load-db", help="Store stations, readings and anomalies in the database")
    sub.add_parser("precompute", help="Cache the heavy model results used by the dashboard (data/precomputed)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    pd.set_option("display.width", 160)

    from energyiq import stations as S

    if args.cmd == "prepare-data":
        from energyiq import sources
        from energyiq.config import SOURCES
        for key in SOURCES:
            sources.download(key)
        print(sources.prepare_all())
    elif args.cmd == "stations":
        print("Demo stations (fictional plants, SIMULATED readings on real NREL TMY3 weather):")
        print(S.station_table()[["station_id", "name", "kind", "rated_kw", "location_weather"]].to_string(index=False))
    elif args.cmd == "kpis":
        from energyiq import service
        ids = [args.station] if args.station else list(S.BY_ID)
        print(pd.DataFrame([service.analyze_station(i)["kpis"] for i in ids]).round(3).to_string(index=False))
    elif args.cmd == "anomalies":
        from energyiq import service
        r = service.analyze_station(args.station)
        print(f"Expected-output model chosen: {r['expected_model']}")
        print(r["events"].drop(columns=["i0", "i1"]).round(0).to_string(index=False))
        ev = r["evaluation"]
        print(f"\nInjected faults found: {ev['found']}/{ev['faults']}  precision {ev['precision']:.0%}  "
              f"impact-weighted recall {ev['impact_weighted_recall']:.0%}")
    elif args.cmd == "forecast":
        from energyiq import forecast
        st = S.BY_ID[args.station]
        score, _ = forecast.backtest(S.readings(st.station_id), st.kind, st.rated_kw, with_weather=args.with_weather)
        label = "WITH actual weather (upper bound)" if args.with_weather else "without a weather forecast"
        print(f"Day-ahead back-test, {label}:")
        print(score.round(3).to_string(index=False))
    elif args.cmd == "country":
        from energyiq import country, forecast
        print(country.profile(args.name).tail(8).round(2).to_string(index=False))
        for col in ("solar_electricity", "wind_electricity"):
            try:
                fc, sc = forecast.annual_forecast(country.series(args.name, col))
                print(f"\n{col} (TWh) forecast, method chosen by back-test:")
                print(fc.round(2).to_string(index=False))
            except (KeyError, ValueError) as e:
                print(f"\n{col}: {e}")
    elif args.cmd == "report":
        from energyiq import reports
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "energyiq_report.xlsx").write_bytes(reports.excel_report())
        (args.out / "energyiq_report.html").write_text(reports.html_report(), encoding="utf-8")
        print(f"Wrote {args.out / 'energyiq_report.xlsx'} and {args.out / 'energyiq_report.html'}")
    elif args.cmd == "precompute":
        from energyiq import service
        out = service.precompute()
        print(f"Cached results for {', '.join(out)} in {service.PRECOMPUTED}")
    elif args.cmd == "load-db":
        from energyiq import db, service
        from energyiq.config import DB_URL
        eng = db.make_engine(DB_URL)
        for st in S.STATIONS:
            r = service.analyze_station(st.station_id)
            db.load_station(eng, st, r["readings"])
            db.save_anomalies(eng, st.station_id, r["events"])
        print(db.query(eng, db.ANOMALY_SUMMARY_SQL).to_string(index=False))
