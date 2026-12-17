"""The shared V2 indicator library survives V2-core deletion at its new home."""
from __future__ import annotations

import importlib


def test_indicators_v2_importable_from_neutral_home():
    mod = importlib.import_module("photontest.indicators_v2")
    assert hasattr(mod, "IndicatorCacheV2")
    assert hasattr(mod, "crsi_2d")


def test_v2_execution_core_is_gone():
    import importlib.util
    assert importlib.util.find_spec("photontest.engine_v2") is None
