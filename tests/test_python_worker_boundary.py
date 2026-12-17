from __future__ import annotations

import multiprocessing as mp
import threading
import time

import numpy as np
import pandas as pd
import pytest

from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import (
    PythonStrategy,
    PythonStrategyCancelledError,
    PythonStrategyTimeoutError,
)


class _NoEntryIsolated(PythonStrategy):
    strategy_id = "tests.isolated-no-entry"

    def compile_entries(self, cache):
        return np.zeros_like(cache.C, dtype=bool)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


class _HangingCallback(PythonStrategy):
    strategy_id = "tests.hanging-callback"
    warmup_bars = 0

    def compile_entries(self, cache):
        return np.ones_like(cache.C, dtype=bool)

    def on_entry(self, ctx):
        while True:
            time.sleep(0.01)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


class _TargetWeightIsolated(PythonStrategy):
    strategy_id = "tests.isolated-target-weight"
    name = "target_weight"
    position_mode = "target"
    qty_type = "weight"
    entry_time = "this_close"
    exit_time = "this_close"

    def compile_targets(self, context):
        assert tuple(context.managed_symbols) == ("AAA",)
        return {"AAA": 0.5}


def _data() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": "AAA",
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1_000.0,
        }
    ).set_index(["date", "symbol"])


def _rising_data() -> pd.DataFrame:
    frame = _data().copy()
    prices = np.asarray([100.0, 110.0, 120.0, 130.0])
    for field in ("O", "C"):
        frame[field] = prices
    frame["H"] = prices + 1.0
    frame["L"] = prices - 1.0
    return frame


def _options(**extra) -> dict:
    return {
        "python_worker_boundary": "isolated_process",
        "account_model": "usd_cash_equities",
        "instrument_metadata_by_symbol": {
            "AAA": {"price_currency": "USD", "point_value": 1}
        },
        **extra,
    }


def _assert_no_python_workers() -> None:
    assert not [
        child
        for child in mp.active_children()
        if child.name == "photontest-python-strategy-worker"
    ]


def test_explicit_python_execution_uses_isolated_worker() -> None:
    result = run_backtest_protocol(
        _NoEntryIsolated(), _data(), options=_options(python_worker_timeout_seconds=60)
    )
    assert result["python_worker_boundary"] == "isolated_process"
    _assert_no_python_workers()


def test_python_target_hook_uses_isolated_worker_and_canonical_engine() -> None:
    result = run_backtest_protocol(
        _TargetWeightIsolated(),
        _rising_data(),
        options=_options(
            python_worker_timeout_seconds=60,
            liquidate_on_end=False,
        ),
    )

    assert result["python_worker_boundary"] == "isolated_process"
    assert _TargetWeightIsolated.contract()["position_mode"] == "target"
    assert result["final_equity"] > 100_000.0
    _assert_no_python_workers()


def test_hanging_callback_times_out_and_worker_is_reaped() -> None:
    started = time.monotonic()
    with pytest.raises(PythonStrategyTimeoutError, match="was terminated"):
        run_backtest_protocol(
            _HangingCallback(),
            _data(),
            options=_options(python_worker_timeout_seconds=0.5),
        )
    assert time.monotonic() - started < 5.0
    _assert_no_python_workers()


def test_cancelled_callback_worker_is_reaped() -> None:
    cancellation = threading.Event()
    cancellation.set()
    with pytest.raises(PythonStrategyCancelledError, match="cancelled"):
        run_backtest_protocol(
            _HangingCallback(),
            _data(),
            options=_options(
                python_worker_timeout_seconds=10,
                python_cancel_event=cancellation,
            ),
        )
    _assert_no_python_workers()
