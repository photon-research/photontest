"""Review findings on the RC-b1 batch: each shape runs on Rust exactly as on Python, or reaches Python's error."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python carry flows for compare_results)
from tests.test_rust_core_target import BASE, _assert_strict, _panel, _python, _rows, _rust, _target

pytest.importorskip("photon_rust_core")

RT = {"timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
      "fee_model": "commission", "bar_core": "off"}


def _flat(opens, closes=None, volume=1_000.):
    opens = np.asarray(opens, dtype=float)
    closes = opens if closes is None else np.asarray(closes, dtype=float)
    dates = pd.bdate_range("2024-01-02", periods=len(opens))
    return pd.DataFrame({"O": opens, "H": np.maximum(opens, closes) + .5, "L": np.minimum(opens, closes) - .5,
                         "C": closes, "V": volume},
                        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))


# 1. [PY] driver.py _commit_entry (P1-C1b): a spill remainder filling into its open position is an add, not a new
# entry, so it skips the StatsGroup MaxEntries gate (and does not count against it).
def test_spill_remainder_skips_the_group_max_entries_gate():
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2", entry_time="next_open",
                                exit_rule="BarsHeld >= 6", qty_type="shares", quantity=100., max_positions=1)
    options = {**RT, "max_volume_participation": .05, "volume_overflow": "spill", "rt_group_caps": True,
               "stats_groups": [{"name": "g", "strategies": ["S"], "max_entries": "Max(0, 1 - PosCount)"}]}
    reference, _ = _assert_strict([strategy], _flat(np.linspace(20., 26., 14)), 100_000., options)
    assert [t["shares"] for t in _rows(reference)[0]["trades"]] == [100.]  # 50 a bar: the remainder filled


# 2. [PY] expression_preparation.py: a Weekly strategy takes ThisClose or NextOpen timing (a non-target exit may be
# NextClose); the run raises before it starts. Rust refuses the shape so the run reaches Python's error.
@pytest.mark.parametrize("clock", [{"decision_timeframe": "1w"}, {"bar_size": "weekly"}])
def test_weekly_target_with_next_close_timing_raises_as_python(clock):
    build = lambda: [_target("w0", "If(C > C[1], 0.3, -0.2)", "weight", "next_close", **clock)]  # noqa: E731
    with pytest.raises(ValueError) as python:
        _python(build(), _panel(bars=80), 100_000., BASE)
    with pytest.raises(type(python.value), match="entry_time='next_close' is unsupported") as rust:
        _rust(build(), _panel(bars=80), 100_000., BASE)
    assert str(rust.value) == str(python.value)


# 3. [PY] compiler.py _compile_round_step: a PriceRound formula negative on any row raises, a row without a fill
# included. Rust raises too (its error falls back to Python, which raises its own).
@pytest.mark.parametrize("make", ["target", "orders"])
def test_negative_price_round_on_a_row_without_a_fill_raises_as_python(make):
    frame = _flat([9.] + [11.] * 11)
    build = (lambda: [_target("t0", "20", price_round="O - 10")]) if make == "target" else (  # noqa: E731
        lambda: [AdvancedStrategy(name="o0", side="long", entry_setup="BarNum == 3", entry_time="next_open",
                                  exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10., price_round="O - 10")])
    with pytest.raises(ValueError) as python:
        _python(build(), frame, 100_000., BASE)
    assert "price_round must be non-negative" in str(python.value)
    with pytest.raises(type(python.value)) as rust:
        _rust(build(), frame, 100_000., BASE)
    assert str(rust.value) == str(python.value)


# 4. [PY] driver.py _record_account_event: funding is position income on the position's own side (_effective_side);
# a target slot of a side="long" strategy holding a short books it in by_side.short.
def test_target_short_funding_attribution_on_its_own_side():
    frame = _panel(bars=40)
    frame["funding_rate"] = np.random.default_rng(1).normal(.0004, .001, len(frame))
    options = {**BASE, "accrue_funding": True, "include_pnl_attribution": True}
    reference, candidate = _assert_strict([_target("t0", "-15")], frame, 100_000., options)
    want, got = _rows(reference)[-1]["pnl_attribution"], _rows(candidate)[-1]["pnl_attribution"]
    assert want is not None and want == got


# 5. [PY] driver.py _trade_value_at_fill: an exit's trade value reads Shares (and PositionShares) as the position's
# shares before the exit, a rebalance trim's too (hand check: the 400 shares held).
@pytest.mark.parametrize("formula,expected", [("PositionShares", 400.), ("Shares", 400.), ("Shares + 1", 401.)])
@pytest.mark.parametrize("rebalance", [True, False], ids=["trim", "exit"])
def test_exit_trade_value_reads_the_position_shares(rebalance, formula, expected):
    from tests.test_rust_core_rebalance import OPTIONS, _drift, _hold, _strict, _trims

    options = {**OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1.,
               "rebalance_target_weights": {"a": .1}} if rebalance else dict(OPTIONS)
    fields = {"exit_trade_value": formula} | ({} if rebalance else {"exit_rule": "BarsHeld >= 9"})
    reference, _ = _strict([_hold("a", quantity=400., **fields)], _drift(), options)
    trades = _trims(reference) if rebalance else _rows(reference)[0]["trades"]
    assert trades and trades[0]["value_out"] == expected
