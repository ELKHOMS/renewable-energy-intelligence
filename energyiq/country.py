"""Country-level solar and wind trends from Our World in Data (real data, CC BY 4.0)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from energyiq.config import SAMPLE_DIR, SOURCES

# OWID rows that are regions or income groups, not countries
AGGREGATE_HINTS = ("(", "World", "Africa", "Asia", "Europe", "America", "Oceania", "income", "OECD", "G20", "G7",
                   "Middle East", "OPEC", "Union", "CIS", "Pacific", "Non-OECD", "Ember")


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DIR / SOURCES["owid_energy"]["file"])


def countries(df: pd.DataFrame | None = None) -> list[str]:
    df = load() if df is None else df
    names = df.loc[df["iso_code"].notna() & ~df["iso_code"].astype(str).str.startswith("OWID"), "country"].unique()
    return sorted(names)


def series(country: str, column: str, df: pd.DataFrame | None = None) -> pd.Series:
    df = load() if df is None else df
    s = df.loc[df["country"] == country, ["year", column]].dropna().set_index("year")[column]
    if s.empty:
        raise KeyError(f"No {column} data for {country}")
    return s.sort_index()


def profile(country: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load() if df is None else df
    cols = ["year", "electricity_demand", "electricity_generation", "solar_electricity", "wind_electricity",
            "renewables_electricity", "solar_share_elec", "wind_share_elec", "renewables_share_elec"]
    return df.loc[df["country"] == country, cols].sort_values("year").reset_index(drop=True)


def growth(s: pd.Series, years: int = 5) -> float:
    s = s.dropna()
    if len(s) <= years or s.iloc[-years - 1] <= 0:
        return np.nan
    return float((s.iloc[-1] / s.iloc[-years - 1]) ** (1 / years) - 1)


def leaderboard(year: int | None = None, min_generation_twh: float = 10.0, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Countries ranked by the share of electricity from solar + wind in one year (default: latest common year)."""
    df = load() if df is None else df
    d = df[df["country"].isin(countries(df))].copy()
    d["solar_wind_share"] = d["solar_share_elec"].fillna(0) + d["wind_share_elec"].fillna(0)
    if year is None:
        cover = d.dropna(subset=["solar_share_elec"]).groupby("year")["country"].nunique()
        year = int(cover[cover >= 0.8 * cover.max()].index.max())
    d = d[(d["year"] == year) & (d["electricity_generation"] >= min_generation_twh)]
    out = d[["country", "electricity_generation", "solar_electricity", "wind_electricity", "solar_share_elec",
             "wind_share_elec", "solar_wind_share"]].sort_values("solar_wind_share", ascending=False)
    out.insert(0, "year", year)
    return out.reset_index(drop=True)


def demand_coverage(country: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """How much of the country's electricity demand solar and wind cover each year."""
    p = profile(country, df)
    p["solar_wind_twh"] = p["solar_electricity"].fillna(0) + p["wind_electricity"].fillna(0)
    p["share_of_demand_pct"] = 100 * p["solar_wind_twh"] / p["electricity_demand"]
    return p[["year", "electricity_demand", "solar_wind_twh", "share_of_demand_pct"]].dropna()
