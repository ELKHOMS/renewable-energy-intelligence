"""Download the real public inputs and rebuild data/sample. Run: python scripts/prepare_data.py"""

import logging

from energyiq import sources
from energyiq.config import SOURCES

logging.basicConfig(level=logging.INFO)
for key in SOURCES:
    sources.download(key)
print(sources.prepare_all())
