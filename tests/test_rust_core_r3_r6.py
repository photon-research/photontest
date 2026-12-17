"""Rust core review 2026-12-03 (TRIAGE R3-R6, LOW, backtests only): supplied Daily sources and a constant QtyRound
formula. Each finding has a red test and a twin, explicit cores and core_path asserted."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(strategies, frame, capital, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _rows(run_backtest(strategies, frame, capital, options))


def _trades(rows):
    # Intraday-panel trades carry timestamps, Daily ones dates.
    return sorted((row.get("strategy_name"), t["symbol"], str(t.get("entry_timestamp", t.get("entry_date"))),
                   str(t.get("exit_timestamp", t.get("exit_date"))), float(t["shares"]))
                  for row in rows for t in row.get("trades", []))


def _coarse(entry=None, drop_volume=False, case=(0, "open")):
    strategies, frame, options, capital = corpus.coarse_case(*case)
    if entry is not None:
        strategies = [replace(st, entry_setup=entry) for st in strategies]
    if drop_volume:
        daily = options["tf_data"]["1d"]
        attrs = dict(daily.attrs)
        daily = daily.drop(columns=["V"])
        daily.attrs.update(attrs)
        options = {**options, "tf_data": {**options["tf_data"], "1d": daily}}
    return strategies, frame, options, capital


# ---- R3: is_in_universe on a supplied Daily-only symbol -----------------------------------------------------------

def test_r3_is_in_universe_on_supplied_daily_symbols_keeps_entries():
    # Every supplied Daily bar of the case is real, so is_in_universe is true where EntrySetup = 1 enters.
    strategies, frame, options, capital = _coarse("1")
    baseline = _trades(_run(strategies, frame, capital, {**options, "core": "rust_only"}))
    strategies, frame, options, capital = _coarse("is_in_universe")
    rows = _run(strategies, frame, capital, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in rows)
    assert baseline and _trades(rows) == baseline


def test_r3_twin_is_in_universe_with_windows_and_an_early_ending_daily_source():
    # windows seed 6: D01's supplied Daily history ends two sessions early and D00 has its own window.
    case = (6, "windows")
    strategies, frame, options, capital = _coarse("1", case=case)
    baseline = _trades(_run(strategies, frame, capital, {**options, "core": "rust_only"}))
    strategies, frame, options, capital = _coarse("is_in_universe", case=case)
    rows = _run(strategies, frame, capital, {**options, "core": "rust_only"})
    assert baseline and _trades(rows) == baseline


# ---- R4: feature providers beside a supplied Daily DataFrame ------------------------------------------------------

_PROVIDER = {"feature_providers": ["tests.feature_provider_helpers:build_quality_provider"]}


def _provider_refusal(case):
    # Rust cannot run this shape yet; it must refuse by name, so core="rust" falls back to Python (not run here:
    # the Python engine is slow) instead of stopping on pandas' ambiguous truth value.
    from photontest.engine.rust.dispatch import RustFallbackRefused

    strategies, frame, options, capital = _coarse(case=case)
    with pytest.raises(RustFallbackRefused, match="the Rust core cannot run this backtest"):
        _run(strategies, frame, capital, {**options, **_PROVIDER, "core": "rust_only"})


def test_r4_feature_provider_with_supplied_daily_frame_is_refused_by_name():
    _provider_refusal((0, "open"))


def test_r4_twin_feature_provider_with_windows_daily_frame_is_refused_by_name():
    _provider_refusal((6, "windows"))


# ---- R5: a QtyRound formula that lowers to a constant -------------------------------------------------------------

def _frame(rows=30, symbols=("A", "B")):
    dates = pd.bdate_range("2024-01-02", periods=rows)
    parts = []
    for k, sym in enumerate(symbols):
        c = 50.0 + k * 7 + np.sin(np.arange(rows) / 2.0) * 3 + np.arange(rows) * 0.1
        parts.append(pd.DataFrame(dict(date=dates, symbol=sym, O=c, H=c + .5, L=c - .5, C=c, V=1e6)))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _qty_round(step):
    return [AdvancedStrategy("Q", "long", "C > C[1]", "BarsHeld >= 2", qty_type="percent", quantity=0.33,
                             qty_round=step, max_positions=2)]


def test_r5_constant_library_qty_round_runs_like_a_numeric_step():
    numeric = _run(_qty_round(10), _frame(), 100_000.0, {"core": "rust_only"})
    rows = _run(_qty_round("LotSize"), _frame(), 100_000.0, {"library": {"LotSize": "10"}, "core": "rust_only"})
    assert _trades(numeric) and _trades(rows) == _trades(numeric)
    assert all(t["shares"] % 10 == 0 for row in rows for t in row["trades"])


def test_r5_twin_negative_constant_qty_round_is_refused_by_name():
    with pytest.raises(Exception, match="QtyRound must be non-negative"):
        _run(_qty_round("LotSize"), _frame(), 100_000.0, {"library": {"LotSize": "-10"}, "core": "rust_only"})


# ---- R6: a supplied Daily source without volume -------------------------------------------------------------------

def test_r6_supplied_daily_without_volume_runs_on_rust_only():
    strategies, frame, options, capital = _coarse(drop_volume=True)
    rows = _run(strategies, frame, capital, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in rows)


def test_r6_twin_windows_daily_source_without_volume_runs_on_rust_only():
    strategies, frame, options, capital = _coarse(drop_volume=True, case=(6, "windows"))
    rows = _run(strategies, frame, capital, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in rows)
    assert _trades(rows)
