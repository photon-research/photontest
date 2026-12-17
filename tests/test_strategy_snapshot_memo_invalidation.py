"""Fresh strategy runtime snapshots after same-bar entry fills.

StrategyM2M/StrategyEquity (and the rest of the strategy runtime snapshot) are
memoized per (strategy, formula bar). An entry fill changes the snapshot, so a
formula evaluated later in the same bar must see the filled position. Re-entry
fills and latency fills used to leave the memo alone, so a close-phase exit rule
read the snapshot cached before the fill.

Each case pins an exit rule to the exact value the fresh snapshot must have,
computed by hand from the fills below (zero fees and slippage, one share, shared
cash, so StrategyEquity = initial capital + realized PnL + StrategyM2M). The stale
value differs, so the exit only fires when the formula reads the fresh one.
Strategy-snapshot ops are outside the compiled core, so bar_core='auto' falls back
to the loop and must match 'off'.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation

A, B = 0, 1
CAPITAL = 100_000.0


def _cells(days: int, *cells):
    out = np.zeros((days, 2), dtype=bool)
    for bar, symbol in cells:
        out[bar, symbol] = True
    return out


def _matrices(days: int, **extra):
    px = np.full((days, 2), 100.0, dtype=np.float64)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices.update(extra)
    return matrices


def _strategy(exit_rule: str, entry_time: str | None = None):
    return AdvancedStrategy(
        name="Real",
        side="long",
        entry_setup="ent",
        setup_score="1",
        exit_stop="90",
        exit_rule=exit_rule,
        exit_time="next_close",
        max_positions=3,
        qty_type="shares",
        quantity=1.0,
        entry_time=entry_time,
    )


def _run(strategy, matrices, *, bar_core="off", **options):
    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=CAPITAL,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    return run_simulation(
        portfolio,
        selector_mode=options.pop("selector_mode", "sequential"),
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
    )


def _trades(state):
    return [
        (t["entry_date"], t["exit_date"], t["symbol_idx"], t["exit_price"], t["exit_kind"])
        for t in state.trades[0]
    ]


def _assert_auto_matches_off(off, strategy, matrices, **options) -> None:
    auto = _run(strategy, matrices, bar_core="auto", **options)
    assert auto.core_path == "core"  # strategy-snapshot ops run on the core
    assert auto.trades[0] == off.trades[0]
    np.testing.assert_array_equal(off.equity_curves, auto.equity_curves)


# Re-entry: bar 0 buys A and B at the close of 100. Bar 1's low on A is 80, so A stops
# out at 90 (realized -10) while the stop check on B caches the bar-0 snapshot
# (A closed, B flat: M2M 0, equity 99_990). A re-enters at the bar-1 close of 95 in the
# same bar (a same-bar re-entry executes only after the exit, at the close: Wave Q1).
# The next_close rule on bar 1 reads formula bar 0 (close 100):
#   fresh StrategyM2M    = (100 - 95) * 1 = 5
#   fresh StrategyEquity = 100_000 - 10 + 5 = 99_995
# Only the sequential selector re-enters before that rule; the realtest selector defers
# a ThisClose re-entry to the close phase, after it.
def _reentry_matrices():
    matrices = _matrices(3, ent=_cells(3, (0, A), (0, B), (1, A)))
    matrices["C"][1, A] = 95.0
    matrices["L"][1, A] = 80.0
    return matrices


_REENTRY = {"block_same_bar_reentry": False}


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_strategy_m2m_is_fresh_after_same_bar_reentry(working_orders_mode):
    matrices = _reentry_matrices()
    strategy = _strategy("StrategyM2M == 5", entry_time="this_close")
    options = dict(working_orders_mode=working_orders_mode, **_REENTRY)

    state = _run(strategy, matrices, **dict(options))

    # A (symbol 0) is checked first and exits at the bar-1 close; its exit refreshes
    # the snapshot, so B then reads M2M 0 and stays open.
    assert _trades(state) == [(0, 1, A, 90.0, "stop"), (1, 1, A, 95.0, "market")]
    assert bool(state.active[0, B])
    _assert_auto_matches_off(state, strategy, matrices, **dict(options))


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_strategy_equity_is_fresh_after_same_bar_reentry(working_orders_mode):
    matrices = _reentry_matrices()
    strategy = _strategy(f"StrategyEquity == {CAPITAL - 10 + 5}", entry_time="this_close")
    options = dict(working_orders_mode=working_orders_mode, **_REENTRY)

    state = _run(strategy, matrices, **dict(options))

    # A exits at 95 (realized 0, total -10); B then reads equity 100_000 - 10 + 0 =
    # 99_990 and stays open.
    assert _trades(state) == [(0, 1, A, 90.0, "stop"), (1, 1, A, 95.0, "market")]
    assert bool(state.active[0, B])
    _assert_auto_matches_off(state, strategy, matrices, **dict(options))


# Latency: every order fills a bar late. B's bar-0 signal fills at the bar-1 open
# (100); A's bar-1 signal fills at the bar-2 open of 95, after the bar-2 stop check
# on B cached the bar-1 snapshot (B flat: M2M 0, equity 100_000). The next_close rule on bar 2 reads formula bar 1 (close 100):
#   fresh StrategyM2M    = (100 - 95) * 1 = 5
#   fresh StrategyEquity = 100_000 + 0 + 5 = 100_005
def _latency_matrices():
    matrices = _matrices(4, ent=_cells(4, (0, B), (1, A)))
    matrices["O"][2, A] = 95.0
    return matrices


@pytest.mark.parametrize(
    "exit_rule",
    ["StrategyM2M == 5", f"StrategyEquity == {CAPITAL + 5}"],
)
def test_strategy_snapshot_is_fresh_after_latency_fill(exit_rule):
    matrices = _latency_matrices()
    strategy = _strategy(exit_rule)

    state = _run(strategy, matrices, fill_latency_bars=1)

    # A exits at the bar-2 close; its exit refreshes the snapshot (realized 5), so
    # B reads M2M 0 / equity 100_005.
    if exit_rule.startswith("StrategyM2M"):
        assert _trades(state) == [(2, 2, A, 100.0, "market")]
        assert bool(state.active[0, B])
    else:
        assert _trades(state) == [(2, 2, A, 100.0, "market"), (1, 2, B, 100.0, "market")]
    _assert_auto_matches_off(state, strategy, matrices, fill_latency_bars=1)
