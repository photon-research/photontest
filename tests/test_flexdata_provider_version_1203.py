"""The 'flexdata' provider is installed as the photondata distribution (rename 2026-12-03)."""
import importlib.metadata
from types import SimpleNamespace

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_loaded_data_provenance


def test_flexdata_provider_version_reads_the_photondata_distribution():
    pytest.importorskip("photondata")
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-02"), "SPY")], names=["date", "symbol"])
    frame = pd.DataFrame({"close": [1.0]}, index=index)
    spec = SimpleNamespace(data_source="flexdata", engine_options={}, start_date=None, end_date=None)
    provenance = build_loaded_data_provenance(spec, frame)
    assert provenance["provider"] == "flexdata"
    assert provenance["provider_version"] == importlib.metadata.version("photondata")
