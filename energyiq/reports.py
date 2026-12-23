"""Excel and HTML reports."""

from __future__ import annotations

import html
import io
from datetime import datetime

import pandas as pd

from energyiq import kpis, service
from energyiq import stations as S

SIM_NOTE = ("Station readings, faults and site loads are SIMULATED from real NREL TMY3 weather for fictional plants. "
            "Country figures are real (Our World in Data).")


def excel_report(station_ids: list[str] | None = None) -> bytes:
    ids = station_ids or [s.station_id for s in S.STATIONS]
    res = {i: service.analyze_station(i) for i in ids}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"note": [SIM_NOTE, f"Generated {datetime.now():%Y-%m-%d %H:%M}"]}).to_excel(xw, sheet_name="About", index=False)
        pd.DataFrame([r["kpis"] for r in res.values()]).to_excel(xw, sheet_name="Station KPIs", index=False)
        for i, r in res.items():
            r["monthly"].to_excel(xw, sheet_name=f"{i} monthly"[:31], index=False)
        ev = pd.concat([r["events"].assign(station_id=i) for i, r in res.items()], ignore_index=True)
        ev.drop(columns=["i0", "i1"], errors="ignore").to_excel(xw, sheet_name="Anomalies", index=False)
        tr = pd.concat([r["truth"] for r in res.values()], ignore_index=True)
        tr.drop(columns=["i0", "i1"], errors="ignore").to_excel(xw, sheet_name="Injected faults", index=False)
    return buf.getvalue()


def html_report(station_ids: list[str] | None = None) -> str:
    ids = station_ids or [s.station_id for s in S.STATIONS]
    rows = []
    for i in ids:
        r = service.analyze_station(i)
        k, e = r["kpis"], r["evaluation"]
        extra = f"PR {k['performance_ratio']:.2f}" if "performance_ratio" in k else f"mean hub wind {k.get('mean_wind_hub_ms', 0):.1f} m/s"
        rows.append(f"<tr><td>{html.escape(k['name'])}</td><td>{k['energy_mwh']:,.0f}</td><td>{100 * k['capacity_factor']:.1f}%</td>"
                    f"<td>{100 * k.get('availability', float('nan')):.1f}%</td><td>{extra}</td>"
                    f"<td>{len(r['events'])}</td><td>{e['found']}/{e['faults']}</td></tr>")
    load_rows = []
    for st in S.STATIONS:
        if st.station_id in ids:
            pc = kpis.production_vs_consumption(S.readings(st.station_id)["power_kw"], S.site_load(st))
            load_rows.append(f"<tr><td>{html.escape(st.name)}</td><td>{pc['self_sufficiency_pct']:.0f}%</td>"
                             f"<td>{pc['self_consumption_pct']:.0f}%</td></tr>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>EnergyIQ report</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#222}}table{{border-collapse:collapse;margin:1rem 0}}
td,th{{border:1px solid #ccc;padding:.35rem .6rem;text-align:right}}td:first-child,th:first-child{{text-align:left}}
.note{{background:#fff4d6;padding:.6rem;border-left:4px solid #e0a800}}</style></head><body>
<h1>EnergyIQ station report</h1><p class="note">{html.escape(SIM_NOTE)}</p>
<h2>Stations</h2><table><tr><th>Station</th><th>Energy (MWh)</th><th>Capacity factor</th><th>Availability</th><th>Efficiency</th>
<th>Anomalies</th><th>Injected faults found</th></tr>{''.join(rows)}</table>
<h2>Production vs site consumption</h2><table><tr><th>Station</th><th>Self-sufficiency</th><th>Self-consumption</th></tr>
{''.join(load_rows)}</table><p>Generated {datetime.now():%Y-%m-%d %H:%M}.</p></body></html>"""
