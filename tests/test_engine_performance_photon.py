from __future__ import annotations

import os
import time

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from tests.engine_fixtures import make_ohlcv


@pytest.mark.perf
def test_photon_second_run_under_threshold():
    if os.getenv("PHOTONTEST_RUN_PERF", "").strip().lower() not in {"1", "true", "yes"}:
        pytest.skip("Set PHOTONTEST_RUN_PERF=1 to run performance tests")
    d, n = 2000, 50
    df = make_ohlcv(n_bars=d, symbols=tuple(f"S{i:03d}" for i in range(n)), seed=1)
    strat = AdvancedStrategy(
        name="perf_photon",
        side="long",
        entry_setup="C > 0",
        exit_rule="BarsHeld >= 2",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    opts = {"engine": "photon"}
    run_backtest_advanced_fast(strat, df, 100000.0, opts)
    t0 = time.perf_counter()
    run_backtest_advanced_fast(strat, df, 100000.0, opts)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0
