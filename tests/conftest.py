import warnings

import pytest

warnings.simplefilter("ignore")


@pytest.fixture(scope="session")
def solar_analysis():
    from energyiq import service
    return service.analyze_station("PV-ALEU")


@pytest.fixture(scope="session")
def wind_analysis():
    from energyiq import service
    return service.analyze_station("WT-ALEU")
