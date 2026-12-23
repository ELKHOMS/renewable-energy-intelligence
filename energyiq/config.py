"""Paths, source URLs and defaults."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
RAW_DIR = DATA_DIR / "raw"

DB_URL = os.environ.get("ENERGYIQ_DB", f"sqlite:///{(DATA_DIR / 'energyiq.db').as_posix()}")

# Real public sources. The processed copies in data/sample are built from these by scripts/prepare_data.py.
SOURCES = {
    "tmy3_greensboro": {
        "url": "https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/data/723170TYA.CSV",
        "title": "NREL TMY3 typical meteorological year, Greensboro Piedmont Triad Intl, NC (USAF 723170)",
        "licence": "US Government work (NREL / NSRDB), redistributed in pvlib-python (BSD-3)",
        "file": "weather_greensboro_tmy3.csv",
    },
    "tmy3_sandpoint": {
        "url": "https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/data/703165TY.csv",
        "title": "NREL TMY3 typical meteorological year, Sand Point, AK (USAF 703165)",
        "licence": "US Government work (NREL / NSRDB), redistributed in pvlib-python (BSD-3)",
        "file": "weather_sandpoint_tmy3.csv",
    },
    "power_curves": {
        "url": "https://raw.githubusercontent.com/wind-python/windpowerlib/master/windpowerlib/oedb/power_curves.csv",
        "title": "Manufacturer power curves from the OpenEnergy Database turbine library, as packaged in windpowerlib",
        "licence": "windpowerlib (MIT); curves compiled from manufacturer brochures",
        "file": "turbine_power_curves.csv",
    },
    "owid_energy": {
        "url": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
        "title": "Our World in Data energy dataset (Ember, Energy Institute Statistical Review, EIA)",
        "licence": "CC BY 4.0",
        "file": "owid_energy_subset.csv",
    },
}

NOMINAL_YEAR = 2025  # TMY months come from different real years; they are placed on one nominal calendar year
