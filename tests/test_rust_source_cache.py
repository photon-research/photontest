"""Source preparation reused across Rust-core runs is keyed on the frame's content, never on its identity alone."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust import source_cache

pytest.importorskip("photon_rust_core")

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", fee_model="commission",
               bar_core="off", liquidate_on_end=True, qty_round_step=0, core="rust")


def _frame():
    dates = pd.bdate_range("2024-01-02", periods=12)
    closes = 100. + np.arange(12.)
    frames = [pd.DataFrame(dict(O=closes - 0.5 + k, H=closes + 2. + k, L=closes - 2. + k, C=closes + k, V=1000.),
                           index=pd.MultiIndex.from_product([dates, [name]], names=["date", "symbol"]))
              for k, name in enumerate(["A", "B"])]
    return pd.concat(frames).sort_index()


def _strategies():
    return [AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 3)", entry_time="next_open",
                             exit_rule="BarsHeld >= 2", exit_time="this_close", qty_type="shares", quantity=10.)]


def test_fingerprint_follows_content_not_identity():
    frame = _frame()
    key = source_cache.fingerprint(frame)
    assert key is not None
    assert source_cache.fingerprint(frame.copy()) == key
    frame.iloc[3, frame.columns.get_loc("C")] += 1.0
    assert source_cache.fingerprint(frame) != key
    renamed = _frame().rename(columns={"V": "Volume"})
    assert source_cache.fingerprint(renamed) != key


def test_reuse_builds_once_per_fingerprint_and_cached_arrays_are_read_only():
    source_cache.clear()
    frame = _frame()
    calls = []

    def build():
        calls.append(1)
        return source_cache.frozen({"x": np.arange(3.)})

    key = source_cache.fingerprint(frame)
    first = source_cache.reuse(frame, key, "item", build)
    assert source_cache.reuse(frame, key, "item", build) is first and len(calls) == 1
    with pytest.raises(ValueError):
        first["x"][0] = 5.0
    copy = frame.copy(deep=False)  # the RTS layer hands each run a shallow copy of the loaded frame
    assert source_cache.reuse(copy, source_cache.fingerprint(copy), "item", build) is first and len(calls) == 1
    frame.iloc[0, 0] += 1.0
    source_cache.reuse(frame, source_cache.fingerprint(frame), "item", build)
    assert len(calls) == 2


def test_repeated_runs_match_and_an_in_place_change_is_seen():
    source_cache.clear()
    frame = _frame()
    first = run_backtest(_strategies(), frame, 100_000., OPTIONS)
    again = run_backtest(_strategies(), frame, 100_000., OPTIONS)
    assert first["core_path"] == again["core_path"] == "rust"
    assert first["equity_curve"] == again["equity_curve"]
    assert first["trades"] == again["trades"]
    frame.loc[(slice(None), "A"), "C"] += 0.4  # in place, same object: exits fill at the new closes
    changed = run_backtest(_strategies(), frame, 100_000., OPTIONS)
    fresh = run_backtest(_strategies(), frame.copy(), 100_000., OPTIONS)
    assert changed["equity_curve"] == fresh["equity_curve"]
    assert changed["trades"] == fresh["trades"]
    assert changed["equity_curve"] != first["equity_curve"]


def test_a_reused_item_raises_its_build_warnings_again():
    source_cache.clear()
    frame = _frame()
    key = source_cache.fingerprint(frame)

    def build():
        import warnings
        warnings.warn("pad sets missing values to 0", UserWarning)
        return 1

    for _ in range(2):
        with pytest.warns(UserWarning, match="pad sets"):
            assert source_cache.reuse(frame, key, "warned", build) == 1


def test_level_unique_matches_pandas_first_seen_order():
    dates = pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-03", "2024-01-01"])
    index = pd.MultiIndex.from_arrays([dates, ["Z", "A", "Z", "M"]], names=["date", "symbol"])
    for level in (0, 1, "symbol"):
        pd.testing.assert_index_equal(source_cache.level_unique(index, level),
                                      index.get_level_values(level).unique())
    missing = pd.MultiIndex.from_arrays([dates, ["Z", None, "Z", "M"]], names=["date", "symbol"])
    pd.testing.assert_index_equal(source_cache.level_unique(missing, 1), missing.get_level_values(1).unique())
