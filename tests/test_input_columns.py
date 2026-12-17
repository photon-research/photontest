"""Unread input columns get no matrices; results are unchanged (engine/input_columns.py)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.input_columns import engine_spelled_names, required_input_columns
from photontest.engine.run import coerce_to_cache, run_backtest
from tests.engine_fixtures import make_ohlcv


def _frame():
    df = make_ohlcv(n_bars=40, symbols=("AAA", "BBB", "CCC"), seed=7).rename(
        columns={"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"})
    rng = np.random.default_rng(1)
    df["MY_SIGNAL"] = rng.normal(size=len(df))
    df["MY_SCORE"] = rng.normal(size=len(df))
    df["MY_SECTOR"] = rng.integers(1, 3, size=len(df)).astype(float)
    df["UNUSED_A"] = rng.normal(size=len(df))
    df["unused_b"] = rng.normal(size=len(df))
    df["split_ratio"] = 1.0  # a fixed name the engine reads by spelling
    return df


def _strategy(**kw):
    base = dict(name="s", side="long", entry_setup="my_signal > 0", setup_score="MY_SCORE",
                exit_rule="bars_held >= 2", max_positions=2, qty_type="percent", quantity=0.4)
    base.update(kw)
    return AdvancedStrategy(**base)


def _run(strategy, frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategy, frame, 10_000.0, {})


def test_scan_keeps_referenced_and_engine_spelled_columns_case_insensitively():
    df = _frame()
    kept = required_input_columns([_strategy(category="MY_SECTOR")], {}, df)
    assert set(kept) == {"MY_SIGNAL", "MY_SCORE", "MY_SECTOR", "split_ratio"}
    assert "is_in_universe" in engine_spelled_names() and "extra" in engine_spelled_names()


def test_columns_named_in_options_are_kept():
    kept = required_input_columns([_strategy()], {"allocator_trace_expressions": {"t": "UNUSED_A * 2"}}, _frame())
    assert "UNUSED_A" in kept and "unused_b" not in kept


def test_python_hook_strategies_and_feature_providers_keep_every_column():
    class Hooked(AdvancedStrategy):
        def on_bar(self, *args, **kwargs):  # reads any matrix
            return None

    df = _frame()
    assert required_input_columns([Hooked(**_strategy().__dict__)], {}, df) is None
    assert required_input_columns([_strategy()], {"feature_providers": ["my_features.py"]}, df) is None


def test_cache_skips_unread_columns_and_records_them():
    df = _frame()
    cache = coerce_to_cache(df, {}, strategies=[_strategy()])
    assert set(cache.extra_matrices) == {"MY_SIGNAL", "MY_SCORE", "split_ratio"}
    assert cache.build_metadata["input_columns_not_loaded"] == ["MY_SECTOR", "UNUSED_A", "unused_b"]
    full = coerce_to_cache(df, {})
    assert {"UNUSED_A", "unused_b", "MY_SECTOR"} <= set(full.extra_matrices)


def test_results_do_not_depend_on_unread_columns():
    df = _frame()
    pruned = _run(_strategy(), df)
    minimal = _run(_strategy(), df[["O", "H", "L", "C", "V", "MY_SIGNAL", "MY_SCORE", "split_ratio"]])
    assert pruned["trades"] and pruned["trades"] == minimal["trades"]
    assert pruned["equity_curve"] == minimal["equity_curve"]
    metadata = pruned["input_manifest"]["metadata"]
    assert metadata["input_columns_not_loaded"] == ["MY_SECTOR", "UNUSED_A", "unused_b"]
    assert "input_columns_not_loaded" not in minimal["input_manifest"]["metadata"]


def test_a_name_hidden_from_the_scan_fails_loudly():
    df = _frame()
    strategy = _strategy()
    cache = coerce_to_cache(df, {}, strategies=[strategy])
    strategy.entry_setup = "UNUSED_A > 0"  # changed after the scan: the column was not loaded
    with pytest.raises(Exception, match="(?i)unknown variable 'unused_a'"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_backtest(strategy, cache, 10_000.0, {})


def test_a_column_has_no_avail_alias():
    # L2: library data-block mode no longer aliases column X to X_avail (it was the column's own value under a
    # name that promises available-bar windows), so X_avail does not keep X and the run is refused.
    df = _frame()
    kept = required_input_columns([_strategy(entry_setup="my_signal_avail > 0")], {}, df)
    assert "MY_SIGNAL" not in kept and "UNUSED_A" not in kept
    with pytest.raises(Exception, match="(?i)my_signal_avail"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_backtest([_strategy(entry_setup="my_signal_avail > 0")], df, 10_000.0,
                         {"use_library_data_block": True, "rt_use_available_bars": True})
