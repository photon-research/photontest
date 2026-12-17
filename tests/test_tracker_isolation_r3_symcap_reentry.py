"""Tracker isolation (E.4): symbol-cap sums and the tracker-only re-entry pass.

1. The max_symbol_exposure quantity sums the real rows of a symbol. Zeroing tracker
   rows in place made the array longer, so NumPy's pairwise sum (and the core's
   npsum) grouped the real values differently from the run without the tracker,
   and a real fill exactly at the cap could flip. Tracker rows are now dropped.
2. A tracker's own exit starts a re-entry pass. That pass must not give real
   resting orders a second evaluation that the run without trackers never makes.

Each case compares the real strategies alone with the same run plus a tracker, on
the loop (bar_core='off') and on bar_core='auto'.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _strategy(name: str, entry_setup: str, *, is_tracker: bool = False, **overrides):
    values = dict(
        name=name,
        side="long",
        entry_setup=entry_setup,
        setup_score="1",
        exit_rule="False",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
        is_tracker=is_tracker,
    )
    values.update(overrides)
    return AdvancedStrategy(**values)


def _run(strategies, matrices, *, capital: float, selector_mode: str = "sequential",
         bar_core: str = "off", **options):
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=capital,
        symbols=[f"S{i}" for i in range(matrices["C"].shape[1])],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_simulation(
            portfolio,
            selector_mode=selector_mode,
            options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core, **options},
        )


def _assert_real_rows_match(strategies, matrices, *, core_path=None, **kwargs):
    reals = [s for s in strategies if not s.is_tracker]
    rows = [k for k, s in enumerate(strategies) if not s.is_tracker]
    alone = _run(reals, matrices, **kwargs)
    both = _run(strategies, matrices, **kwargs)
    if core_path is not None:
        assert alone.core_path == core_path
        assert both.core_path == core_path
    for i, k in enumerate(rows):
        assert alone.trades[i] == both.trades[k], reals[i].name
        np.testing.assert_array_equal(alone.shares[i], both.shares[k])
        np.testing.assert_array_equal(alone.active[i], both.active[k])
    np.testing.assert_array_equal(alone.equity_curves[:, 0], both.equity_curves[:, 0])
    return alone, both


# --- 1. symbol-cap sums --------------------------------------------------------

_PX = 10000.0
# Six held quantities plus a last real entry that lands exactly on the cap. With a
# zero tracker row the pairwise sum of the held shares rounds one ULP higher.
_QTYS = [0.29, 0.45, 0.18, 0.57, 0.55, 0.07, 0.06]


def _cap() -> float:
    held = float(np.sum(np.array(_QTYS[:-1] + [0.0])))
    return abs((held + _QTYS[-1]) * _PX) / 100_000.0


def _symcap_matrices(days: int, n_symbols: int = 1):
    px = np.full((days, n_symbols), _PX)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices["go"] = np.ones(px.shape, dtype=bool)
    matrices["never"] = np.zeros(px.shape, dtype=bool)
    early = np.zeros(px.shape, dtype=bool)
    early[0, :] = True
    late = np.zeros(px.shape, dtype=bool)
    late[2, :] = True
    matrices["early"] = early
    matrices["late"] = late
    return matrices


def test_zero_row_changes_the_pairwise_sum():
    """Guards the premise: without it the cases below would not exercise the leak."""
    held = _QTYS[:-1] + [0.0]
    assert float(np.sum(np.array(held))) != float(np.sum(np.array([0.0] + held)))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("tracker_first", [True, False])
@pytest.mark.parametrize("n_symbols", [1, 2])
def test_symbol_cap_ignores_idle_tracker_row(bar_core, tracker_first, n_symbols):
    reals = [_strategy(f"R{i}", "go", quantity=q, exit_rule="BarsHeld >= 2")
             for i, q in enumerate(_QTYS)]
    tracker = _strategy("T", "never", is_tracker=True)
    strategies = [tracker, *reals] if tracker_first else [*reals, tracker]
    alone, _ = _assert_real_rows_match(
        strategies,
        _symcap_matrices(4, n_symbols),
        capital=100_000.0,
        bar_core=bar_core,
        core_path="core" if bar_core == "auto" else None,
        allow_multi_strategy_same_symbol=True,
        max_symbol_exposure=_cap(),
    )
    # the last real entry sits exactly on the cap and is admitted
    assert alone.trades[len(reals) - 1]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_creation_time_symbol_cap_seed_ignores_idle_tracker_row(bar_core):
    reals = [_strategy(f"R{i}", "early", quantity=q, exit_rule="BarsHeld >= 5")
             for i, q in enumerate(_QTYS[:-1])]
    reals.append(_strategy("R6", "late", quantity=_QTYS[-1], exit_rule="BarsHeld >= 5"))
    tracker = _strategy("T", "never", is_tracker=True)
    alone, _ = _assert_real_rows_match(
        [tracker, *reals],
        _symcap_matrices(8),
        capital=100_000.0,
        selector_mode="realtest",
        bar_core=bar_core,
        core_path="core" if bar_core == "auto" else None,
        working_orders_mode="creation_time",
        allow_multi_strategy_same_symbol=True,
        max_symbol_exposure=_cap(),
    )
    assert alone.trades[len(reals) - 1]


# --- 2. tracker-only re-entry pass ---------------------------------------------

_D, _N = 3, 3
_REENTRY = dict(capital=1000.0, working_orders_mode="creation_time", entry_order_days=5,
                block_same_bar_reentry=False)


def _cells(*cells):
    out = np.zeros((_D, _N), dtype=bool)
    for bar, symbol in cells:
        out[bar, symbol] = True
    return out


def _reentry_matrices():
    px = np.full((_D, _N), 100.0)
    matrices = {key: px.copy() for key in ("O", "H", "L", "C")}
    matrices["is_in_universe"] = np.ones(px.shape, dtype=bool)
    matrices.update(entA=_cells((0, 0)), entB=_cells((0, 1)), entC=_cells((0, 2)),
                    limB=np.full((_D, _N), 50.0))
    matrices["L"][1, 1] = 40.0  # R2's resting limit on B is touched on bar 1
    matrices["L"][1, 2] = 80.0  # the tracker's stop on C fires on bar 1
    return matrices


def _resting_limit():
    return _strategy("R2", "entB", quantity=10.0, entry_limit="limB")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector_mode", ["sequential", "turns", "global"])
def test_tracker_exit_does_not_retry_real_resting_order_after_partial_exit(selector_mode, bar_core):
    """A real partial stop frees cash without marking an exit; the main pass could not
    fill R2 (no cash). Without the tracker no re-entry pass runs, so R2 stays unfilled."""
    matrices = _reentry_matrices()
    matrices["L"][1, 0] = 80.0  # R1's 50% partial stop at 90 frees cash
    r1 = _strategy("R1", "entA", quantity=10.0, exit_stop="90", exit_stop_qty="0.5")
    tracker = _strategy("T", "entC", is_tracker=True, exit_stop="90")
    alone, both = _assert_real_rows_match(
        [r1, _resting_limit(), tracker], matrices, selector_mode=selector_mode,
        bar_core=bar_core, **_REENTRY,
    )
    assert alone.shares[1][1] == 0.0  # R2 never fills
    assert len(both.trades[2]) == 1  # the tracker still exits on its own stop


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_tracker_exit_does_not_retry_real_resting_order_after_ruin_recovery(bar_core):
    """Capital-sizing ruin blocks new exposure at the open valuation and clears at the
    close valuation that governs the re-entry phase (compiled core path)."""
    matrices = _reentry_matrices()
    matrices["O"][1, 0] = 10.0
    matrices["L"][1, 0] = 10.0
    r1 = _strategy("R1", "entA", quantity=20.0)
    tracker = _strategy("T", "entC", is_tracker=True, exit_stop="90")
    alone, _ = _assert_real_rows_match(
        [r1, _resting_limit(), tracker], matrices, bar_core=bar_core,
        core_path="core" if bar_core == "auto" else None,
        capital_factor=4.0, allow_negative_free_cash=True, **_REENTRY,
    )
    assert alone.shares[1][1] == 0.0  # R2 never fills


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_real_exit_still_retries_real_resting_order(bar_core):
    """Control: a real exit makes the pass due in both runs, which must agree. R2's limit,
    touched intrabar, may not fill there: the touch may have preceded the stop (Wave Q1)."""
    matrices = _reentry_matrices()
    matrices["L"][1, 0] = 80.0
    r1 = _strategy("R1", "entA", quantity=10.0, exit_stop="90")
    tracker = _strategy("T", "entC", is_tracker=True, exit_stop="90")
    alone, _ = _assert_real_rows_match(
        [r1, _resting_limit(), tracker], matrices, bar_core=bar_core, **_REENTRY,
    )
    assert alone.trades[0] and alone.trades[0][0]["exit_kind"] == "stop"
    assert alone.shares[1][1] == 0.0
