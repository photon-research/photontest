"""Entry formulas read the setup bar, whether they compile to a matrix or run at runtime.

RealTest rule (docs/realtest_guide.txt lines 6131-6148; line 18359 for Quantity):
for EntryTime NextOpen, Intraday (limit/stop) and NextClose the "current bar" of
EntrySetup is the bar before the entry bar (the setup bar), and all other
entry-related formulas (Quantity, QtyFinal, SetupSkip, EntrySkip, EntryScore, ...)
use the same current bar. ThisClose reads the entry bar. Account state (equity,
cash, exposures, position counts) is read when the entry is processed and is not
rolled back to the setup bar.

PhotonTest shifts static entry matrices one row, so a static formula reads the
setup bar. A formula that needs runtime evaluation (it mentions account state or a
portfolio aggregate, or it is EntrySkip/QtyFinal/EntryScore/StrategyScore) must
read the same row: adding ``+ equity * 0`` must not move it to the fill bar.
``entry_quantity_expr_timing="fill_bar"`` (it moves the quantity to the fill bar) is refused when the
quantity reads the fill bar's high, low, close or volume (Wave Q4, D5). Resting (working) orders keep the setup row of the bar that created them.

The main frame makes the setup bar and the fill bar disagree on every bar: the open
is 10 and the close alternates 11 (up, even bars) and 9 (down, odd bars). Values are
checked against oracles computed from the frame, since loop/core parity passes when
both paths are wrong; perturbation tests change only the fill bar (must not matter)
or only the setup bar (must matter).

The file has two groups:

- CORE-ENGAGED (``test_core_*``): run with ``bar_core="off"`` and ``"auto"``; the
  auto run must report ``core_path == "core"`` and give the same trades.
- LOOP-ONLY (``test_loop_only_*``): the compiled core refuses these (NextClose,
  the typed SetupSkip guard, the >64-candidate SetupSkip batch, EntryScore
  formulas, EntryScore, StrategyScore, data-reading MaxSetups, Orders
  mode). They run ``bar_core="off"`` only and are not core coverage.

``*_control_*`` tests pin behaviour that is already right and must stay so.
"""
from __future__ import annotations

import copy
import sys
import warnings
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.types import (
    SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT,
    SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT,
)

OPEN = 10.0
N_BARS = 10
BASE = {"liquidate_on_end": True}
QTY = "if(C > O, 10, 20)"


class Trade(NamedTuple):
    strategy: str
    symbol: str
    bar: int
    shares: float
    side: str
    kind: str
    exit: int


def _closes(n: int = N_BARS, phase: int = 0) -> np.ndarray:
    """Close 11 (up) on bars where ``bar + phase`` is even, else 9 (down)."""
    return np.where((np.arange(n) + phase) % 2 == 0, 11.0, 9.0)


def _frame(closes: dict[str, np.ndarray], **broadcast: np.ndarray) -> pd.DataFrame:
    """One (date, symbol) frame; ``broadcast`` columns take the same value for every symbol."""
    n = len(next(iter(closes.values())))
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = [
        pd.DataFrame(
            {"O": OPEN, "H": 12.0, "L": 8.0, "C": np.asarray(close, dtype=float), "V": 1e6},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]),
        )
        for symbol, close in closes.items()
    ]
    frame = pd.concat(parts).sort_index()
    for name, values in broadcast.items():
        frame[name] = np.repeat(np.asarray(values, dtype=float), len(closes))
    return frame


def _strategy(**overrides: Any) -> AdvancedStrategy:
    """Enter every bar (market, next open), hold one bar; the exit frees the slot."""
    fields: dict[str, Any] = dict(
        name="q", side="long", entry_setup="C > 0", entry_time="next_open",
        exit_rule="BarsHeld >= 1", exit_time="next_open",
        qty_type="shares", quantity=1, max_positions=1,
    )
    fields.update(overrides)
    return AdvancedStrategy(**fields)


def _run(strategies, frame, options, *, capital: float = 100_000.0, bar_core: str):
    """``run_backtest`` recording each run's ``core_path`` and compiled portfolio."""
    paths: list[str | None] = []
    compiled: list[Any] = []
    real = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        compiled.append(portfolio)
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(
                copy.deepcopy(strategies), frame, capital, dict(options, bar_core=bar_core)
            )
    finally:
        run_module.run_simulation = real
    return result, paths, compiled


def _trades(result) -> list[Trade]:
    items = result if isinstance(result, list) else [result]
    return sorted(
        Trade(str(item.get("strategy_name") or item.get("name") or ""), str(t["symbol"]),
              int(t["entry_date"]), float(t["shares"]), str(t["side"]), str(t["entry_kind"]),
              int(t["exit_date"]))
        for item in items
        if item.get("strategy_name") != "PORTFOLIO"
        for t in item["trades"]
    )


def _core_engaged(strategies, frame, options, capital: float = 100_000.0):
    """Loop and compiled core: the core must run and give the loop's trades."""
    loop, loop_paths, compiled = _run(strategies, frame, options, capital=capital, bar_core="off")
    core, core_paths, _ = _run(strategies, frame, options, capital=capital, bar_core="auto")
    assert loop_paths == [None], loop_paths
    assert core_paths == ["core"], core_paths
    assert _trades(core) == _trades(loop), (_trades(core), _trades(loop))
    return _trades(loop), compiled[0].strategies


def _loop_only(strategies, frame, options, capital: float = 100_000.0):
    """The Python loop alone, for cases the compiled core refuses."""
    result, paths, compiled = _run(strategies, frame, options, capital=capital, bar_core="off")
    assert paths == [None], paths
    return _trades(result), compiled[0].strategies


def _sizes(trades: list[Trade]) -> list[tuple[int, float]]:
    return [(t.bar, t.shares) for t in trades]


def _entries(trades: list[Trade]) -> list[tuple[str, int]]:
    return [(t.symbol, t.bar) for t in trades]


def _entry_bars(shifted: bool, n: int = N_BARS) -> list[int]:
    return list(range(1, n)) if shifted else list(range(n))


def _read_row(bar: int, shifted: bool) -> int:
    """The bar an entry formula reads: the setup bar when shifted, else the entry bar."""
    return bar - 1 if shifted else bar


def _sizing_oracle(closes, *, shifted: bool, read_fill_bar: bool = False, bars=None) -> list[tuple[int, float]]:
    """``if(C > O, 10, 20)`` evaluated on the row each entry must read."""
    out = []
    for bar in _entry_bars(shifted, len(closes)) if bars is None else bars:
        row = bar if read_fill_bar else _read_row(bar, shifted)
        out.append((bar, 10.0 if closes[row] > OPEN else 20.0))
    return out


def _skip_oracle(closes: dict[str, np.ndarray], *, shifted: bool, read_fill_bar: bool = False,
                 bars=None) -> list[tuple[str, int]]:
    """Entries left after skipping every setup whose read row closed down (``C < O``)."""
    n = len(next(iter(closes.values())))
    return sorted(
        (symbol, bar)
        for symbol, close in closes.items()
        for bar in (_entry_bars(shifted, n) if bars is None else bars)
        if close[bar if read_fill_bar else _read_row(bar, shifted)] > OPEN
    )


# name: (strategy overrides, options, shifted entry context)
TIMINGS: dict[str, tuple[dict[str, Any], dict[str, Any], bool]] = {
    "next_open": ({}, {}, True),
    # the limit is far above the price, so the order fills at the open of the entry bar
    "intraday": ({"entry_time": "intraday", "entry_limit": "C * 10"}, {}, True),
    "next_close": ({"entry_time": "next_close"}, {}, True),
    "unset_prev_bar": ({"entry_time": None}, {}, True),
    "this_close": ({"entry_time": "this_close"}, {}, False),
    "unset_same_bar": ({"entry_time": None}, {"use_prev_bar_for_entries": False}, False),
}
# unset_same_bar fills at the signal bar's open; formulas that read its close are refused there (Wave Q4).
CORE_TIMINGS = ["next_open", "intraday", "unset_prev_bar", "this_close"]

SKIP_CLOSES = {"A": _closes(phase=0), "B": _closes(phase=1)}

# kind: (strategy overrides, oracle, compiled field that must hold it, core runs it today)
FORMULAS: dict[str, tuple[dict[str, Any], str, str, bool]] = {
    "quantity_static": ({"quantity_expr": QTY}, "size", "quantity_matrix", True),
    "quantity_runtime": ({"quantity_expr": QTY + " + equity * 0"}, "size", "quantity_ast", True),
    "quantity_runtime_ast": ({"quantity_expr": QTY + " + 0 * PositionSum(1)"}, "size", "quantity_fallback_ast", True),
    "qty_final": ({"qty_final": QTY, "quantity": 1000}, "size", "qty_final_ast", True),
    "entry_skip_flat": ({"entry_skip": "C < O"}, "skip", "entry_skip_ast", True),
    "entry_skip_ast": ({"entry_skip": "(C < O) + 0 * PositionSum(1)"}, "skip", "entry_skip_fallback_ast", True),
    "setup_skip_static": ({"setup_skip": "C < O"}, "skip", "setup_skip_matrix", True),
    "setup_skip_ast": ({"setup_skip": "(C < O) + 0 * PositionSum(1)"}, "skip", "setup_skip_fallback_ast", True),
    "setup_skip_ast_combined": (
        {"setup_skip": "(C < O) | (Combined(PositionSum(Side < 0, symbol)) > 0)"}, "skip",
        "setup_skip_fallback_ast", True,
    ),
    # FlatExpr SetupSkip: two symbols take the per-symbol path
    "setup_skip_flat_equity": ({"setup_skip": "(C < O) + 0 * Equity"}, "skip", "setup_skip_ast", True),
    "setup_skip_flat_poscount": ({"setup_skip": "(C < O) & (PosCount >= 0)"}, "skip", "setup_skip_ast", True),
}
CORE_FORMULAS = [kind for kind, spec in FORMULAS.items() if spec[3]]
FLAT_SETUP_SKIPS = ["setup_skip_flat_equity", "setup_skip_flat_poscount"]
RUNTIME_CORE_FORMULAS = [kind for kind in CORE_FORMULAS if kind not in {"quantity_static", "setup_skip_static"}]
QTY_KINDS = ["quantity_static", "quantity_runtime", "quantity_runtime_ast"]


def _check_formula(kind: str, runner, *, timing: str, options: dict[str, Any] | None = None,
                   read_fill_bar: bool = False, **overrides: Any):
    """Run one formula kind on its frame and compare with the row it must read."""
    fields, oracle, family, _ = FORMULAS[kind]
    timing_overrides, timing_options, shifted = TIMINGS[timing]
    opts = dict(BASE, **timing_options, **(options or {}))
    if oracle == "size":
        closes = _closes()
        trades, compiled = runner(
            [_strategy(**fields, **timing_overrides, **overrides)], _frame({"A": closes}), opts
        )
        assert _sizes(trades) == _sizing_oracle(closes, shifted=shifted, read_fill_bar=read_fill_bar)
    else:
        trades, compiled = runner(
            [_strategy(max_positions=2, **fields, **timing_overrides, **overrides)], _frame(SKIP_CLOSES), opts
        )
        assert _entries(trades) == _skip_oracle(SKIP_CLOSES, shifted=shifted, read_fill_bar=read_fill_bar)
    assert getattr(compiled[0], family) is not None, family
    if timing == "intraday":
        assert {t.kind for t in trades} == {"limit"}
    return trades, compiled[0]


# =====================================================================================
# CORE-ENGAGED
# =====================================================================================


@pytest.mark.parametrize("timing", CORE_TIMINGS)
@pytest.mark.parametrize("kind", CORE_FORMULAS)
def test_core_entry_formula_reads_setup_row(kind: str, timing: str) -> None:
    """Quantity (matrix, FlatExpr, AST family), QtyFinal, EntrySkip and SetupSkip."""
    _check_formula(kind, _core_engaged, timing=timing)


@pytest.mark.parametrize("kind", CORE_FORMULAS)
def test_core_same_bar_open_fill_reading_the_signal_bar_close_is_refused(kind: str) -> None:
    """use_prev_bar_for_entries=False with EntryTime unset fills at the signal bar's open; a formula that reads
    that bar's close would decide it with later data (Wave Q4)."""
    with pytest.raises(ValueError, match="use_prev_bar_for_entries=False without an explicit entry_time"):
        _check_formula(kind, _core_engaged, timing="unset_same_bar")


def test_core_fill_bar_quantity_timing_is_refused() -> None:
    """``entry_quantity_expr_timing="fill_bar"`` with a quantity that reads the fill bar's close (Wave Q4; D5
    allows a formula that reads only the fill bar's open)."""
    with pytest.raises(ValueError, match="entry_quantity_expr_timing='fill_bar'"):
        _check_formula("quantity_static", _core_engaged, timing="next_open",
                       options={"entry_quantity_expr_timing": "fill_bar"})


# --- EntryScore matrix (the core runs it under creation_time only) --------------------

SCORE_SIGNS = {"high_close_first": 1.0, "low_close_first": -1.0}


def _score_forms(sign: float) -> dict[str, str]:
    base = "C" if sign > 0 else "-C"
    return {"static": base, "formula": base + " + 0 * Equity"}


def _assert_setup_leader_fills_first(trades: list[Trade], *, sign: float, shifted: bool) -> None:
    """Cash covers one full 10-share entry: the setup-row leader must get the bigger fill."""
    for bar in _entry_bars(shifted):
        row = _read_row(bar, shifted)
        leader = max(SKIP_CLOSES, key=lambda symbol: sign * SKIP_CLOSES[symbol][row])
        shares = {t.symbol: t.shares for t in trades if t.bar == bar}
        assert leader in shares, (bar, shares)
        assert all(shares[leader] > value for symbol, value in shares.items() if symbol != leader), (
            bar, leader, shares,
        )
    first = _entry_bars(shifted)[0]
    leader = max(SKIP_CLOSES, key=lambda symbol: sign * SKIP_CLOSES[symbol][_read_row(first, shifted)])
    assert (leader, first, 10.0) in {(t.symbol, t.bar, t.shares) for t in trades}


def _entry_score_case(runner, *, form: str, sign: float, mode: str, timing: str):
    overrides, options, shifted = TIMINGS[timing]
    expr = _score_forms(sign)[form]
    trades, compiled = runner(
        [_strategy(entry_score=expr, quantity=10, max_positions=2, **overrides)], _frame(SKIP_CLOSES),
        dict(BASE, working_orders_mode=mode, **options), capital=150.0,
    )
    family = "entry_score_matrix" if form == "static" else "entry_score_ast"
    assert getattr(compiled[0], family) is not None
    _assert_setup_leader_fills_first(trades, sign=sign, shifted=shifted)


@pytest.mark.parametrize("timing", ["next_open", "intraday", "this_close"])
@pytest.mark.parametrize("sign", list(SCORE_SIGNS))
def test_core_entry_score_matrix_ranks_on_setup_row(sign: str, timing: str) -> None:
    _entry_score_case(_core_engaged, form="static", sign=SCORE_SIGNS[sign], mode="creation_time", timing=timing)


# --- Resting orders keep the setup row of the bar that created them -------------------


def _run_resting(strategy: AdvancedStrategy, mode: str, bar_core: str, **extra_matrices: np.ndarray):
    """The pending-order data of tests/test_qty_final_pending_context.py.

    The setup is true on row 0 only, so the ``C - 1`` = 99 limit order is created
    for bar 1; bar 1's low (200) misses it and bar 2's low (98) fills it. Closes are
    100, 200, 300: an entry sized on row 0 buys ``C / 10`` = 10 shares. The same
    options dict goes to compile and run.
    """
    close = np.asarray([[100.0], [200.0], [300.0], [200.0]])
    low = close.copy()
    low[1, 0] = 200.0
    low[2, 0] = 98.0
    entry = np.asarray([[True], [False], [False], [False]])
    matrices = {
        "O": close.copy(), "H": close + 2.0, "L": low, "C": close,
        "V": np.full_like(close, 1_000.0), "entry": entry,
        "is_in_universe": np.ones_like(entry, dtype=bool), **extra_matrices,
    }
    options = {
        "use_prev_bar_for_entries": True, "timeframe": "1d", "working_orders_mode": mode,
        "entry_order_days": 3, "qty_round_step": 0, "liquidate_on_end": False,
        "allocator_mode": "realtest", "selector_mode": "realtest", "bar_core": bar_core,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portfolio = compile_portfolio([copy.deepcopy(strategy)], matrices, options=options,
                                      initial_capital=100_000.0)
        state = run_simulation(portfolio, options=options)
    return int(state.entry_bar_idx[0, 0]), float(state.shares[0, 0]), state.core_path


def _resting_strategy(**overrides: Any) -> AdvancedStrategy:
    fields: dict[str, Any] = dict(
        name="resting", side="long", max_positions=2, qty_type="shares", quantity=1,
        entry_setup="entry", entry_limit="C - 1", entry_time="intraday", exit_rule="False",
    )
    fields.update(overrides)
    return AdvancedStrategy(**fields)


def _assert_resting(strategy: AdvancedStrategy, mode: str, shares: float = 10.0, **extra_matrices) -> None:
    loop = _run_resting(strategy, mode, "off", **extra_matrices)
    core = _run_resting(strategy, mode, "auto", **extra_matrices)
    assert loop[2] is None and core[2] == "core", (loop[2], core[2])
    assert core[:2] == loop[:2], (core, loop)
    # filled one bar after creation, sized on the creation bar's setup row (row 0)
    assert loop[:2] == (2, pytest.approx(shares)), loop


RESTING_QTY_FORMS = {
    "static": "C / 10",
    "runtime": "C / 10 + equity * 0",
    "runtime_ast": "C / 10 + 0 * PositionSum(1)",
}


@pytest.mark.parametrize("mode", ["creation_time"])
def test_core_resting_order_qty_final_keeps_creation_setup_row_unclocked(mode: str) -> None:
    """Unclocked twin of test_pending_qty_final_keeps_original_setup_row_context."""
    _assert_resting(_resting_strategy(qty_final="C / 10"), mode)


@pytest.mark.parametrize("mode", ["creation_time"])
@pytest.mark.parametrize("form", list(RESTING_QTY_FORMS))
def test_core_resting_order_quantity_keeps_creation_setup_row_unclocked(form: str, mode: str) -> None:
    _assert_resting(_resting_strategy(quantity_expr=RESTING_QTY_FORMS[form]), mode)


@pytest.mark.parametrize("mode", ["creation_time"])
@pytest.mark.parametrize("form", list(RESTING_QTY_FORMS))
def test_core_resting_order_quantity_keeps_creation_setup_row_clocked(form: str, mode: str) -> None:
    """A carried clock (allow_missing_bar) must size a resting order like its static twin."""
    _assert_resting(_resting_strategy(quantity_expr=RESTING_QTY_FORMS[form], allow_missing_bar=True), mode)


@pytest.mark.parametrize("clocked", [False, True], ids=["unclocked", "carried_clock"])
@pytest.mark.parametrize("mode", ["creation_time"])
def test_core_resting_order_qty_final_keeps_qty_round_on_creation_row(mode: str, clocked: bool) -> None:
    """QtyRound keeps the creation row of its (shifted) matrix; QtyFinal data reads row 0.

    ``qr`` is 4 on row 0 and 1 elsewhere, so the shifted QtyRound matrix holds 4 on
    the creation bar. QtyFinal ``C / 7`` on row 0 is 14.29, floored to 12. Reading
    QtyRound one row earlier (no step) would give 14.29; the raw row 1 would give 14.
    """
    qr = np.asarray([[4.0], [1.0], [1.0], [1.0]])
    strategy = _resting_strategy(qty_final="C / 7", quantity=100, qty_round="qr",
                                 allow_missing_bar=True if clocked else None)
    _assert_resting(strategy, mode, shares=12.0, qr=qr)


# --- Perturbation: the fill bar is invisible, the setup bar is not ----------------------

PERTURB_N, SETUP_ROW, FILL_ROW = 6, 2, 3


def _perturbation_frames(base: dict[str, np.ndarray], setup_closes: dict[str, float],
                         fill_closes: dict[str, float]):
    """The base frame, a copy that changes only the fill bar's C/H/L (not O, so fills
    stay put), and a copy that changes only the setup bar's C. ``sig`` is true on the
    setup row only, so the one entry is at the fill bar."""
    sig = np.zeros(PERTURB_N)
    sig[SETUP_ROW] = 1.0
    base_frame = _frame(base, sig=sig)
    dates = pd.bdate_range("2024-01-02", periods=PERTURB_N)
    fill_frame = base_frame.copy()
    for symbol, close in fill_closes.items():
        fill_frame.loc[(dates[FILL_ROW], symbol), ["C", "H", "L"]] = [close, 14.0, 6.0]
    setup_frame = base_frame.copy()
    for symbol, close in setup_closes.items():
        setup_frame.loc[(dates[SETUP_ROW], symbol), "C"] = close
    return base_frame, fill_frame, setup_frame


def _one_symbol_perturbation():
    close = np.full(PERTURB_N, 9.0)
    close[SETUP_ROW] = 11.0  # setup bar up, fill bar down
    return _perturbation_frames({"A": close}, {"A": 9.0}, {"A": 11.0})


def _assert_perturbation(runner, strategies, frames, capital: float = 100_000.0, options=None) -> None:
    base_frame, fill_frame, setup_frame = frames
    opts = dict(BASE, **(options or {}))
    base, _ = runner(strategies, base_frame, opts, capital=capital)
    fill, _ = runner(strategies, fill_frame, opts, capital=capital)
    setup, _ = runner(strategies, setup_frame, opts, capital=capital)
    assert fill == base, ("fill-bar data changed the entry", base, fill)
    assert setup != base, ("setup-bar data did not change the entry", base, setup)
    assert {t.bar for t in base} == {FILL_ROW}, base


@pytest.mark.parametrize("timing", ["next_open", "intraday"])
@pytest.mark.parametrize("kind", RUNTIME_CORE_FORMULAS)
def test_core_fill_bar_perturbation_is_invisible(kind: str, timing: str) -> None:
    overrides, options, _ = TIMINGS[timing]
    strategy = _strategy(entry_setup="sig > 0", **FORMULAS[kind][0], **overrides)
    _assert_perturbation(_core_engaged, [strategy], _one_symbol_perturbation(), options=options)


# --- Controls (already right) -----------------------------------------------------------


@pytest.mark.parametrize("timing", ["next_open", "intraday"])
@pytest.mark.parametrize("kind", CORE_FORMULAS)
def test_core_control_carried_clock_reads_source_row(kind: str, timing: str) -> None:
    _, compiled = _check_formula(kind, _core_engaged, timing=timing, allow_missing_bar=True)
    assert compiled.entry_source_rows is not None


# A weekly decision clock on daily bars: entries on Mondays (bars 9, 14, 19, 24)
# from Friday decisions. Rows 7/8 and 18/19 differ, so a read one row early or late shows.
DTF_N = 25
DTF_UP_ROWS = [0, 1, 4, 5, 6, 7, 9, 10, 12, 16, 19, 20, 22, 23]
DTF_ENTRY_BARS = [9, 14, 19, 24]


def _dtf_closes() -> np.ndarray:
    close = np.full(DTF_N, 9.0)
    close[DTF_UP_ROWS] = 11.0
    return close


@pytest.mark.parametrize("kind", ["quantity_static", "quantity_runtime", "quantity_runtime_ast", "qty_final"])
def test_core_control_decision_clock_sizing_reads_setup_row(kind: str) -> None:
    closes = _dtf_closes()
    trades, _ = _core_engaged([_strategy(decision_timeframe="1w", **FORMULAS[kind][0])],
                              _frame({"A": closes}), BASE)
    assert _sizes(trades) == _sizing_oracle(closes, shifted=True, bars=DTF_ENTRY_BARS)


@pytest.mark.parametrize("kind", ["entry_skip_flat", "entry_skip_ast", "setup_skip_static", "setup_skip_ast"])
def test_core_decision_clock_skip_reads_setup_row(kind: str) -> None:
    closes = {"A": _dtf_closes()}
    trades, _ = _core_engaged([_strategy(decision_timeframe="1w", **FORMULAS[kind][0])], _frame(closes), BASE)
    assert _entries(trades) == _skip_oracle(closes, shifted=True, bars=DTF_ENTRY_BARS)


@pytest.mark.parametrize("timing", ["next_open", "intraday", "this_close"])
def test_core_control_account_state_quantity_reads_the_previous_close_account(timing: str) -> None:
    """``equity / 100`` sizes on the account at the close of the bar before the entry bar
    (RealTest S.Alloc, jobs 23b0e684 and afa29b90): the prior position marked at that close,
    not realized at its exit on this bar's open.

    Opens rise 2 per bar and closes sit 1 above the open, so every held position
    gains; the marked close and the realized exit differ.
    """
    overrides, options, shifted = TIMINGS[timing]
    n, capital = N_BARS, 10_000.0
    opens = OPEN + 2.0 * np.arange(n)
    closes = opens + 1.0
    dates = pd.bdate_range("2024-01-02", periods=n)
    frame = pd.DataFrame(
        {"O": opens, "H": opens + 3.0, "L": opens - 3.0, "C": closes, "V": 1e6},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
    )
    trades, _ = _core_engaged([_strategy(quantity_expr="equity / 100", **overrides)], frame,
                              dict(BASE, **options), capital=capital)
    held, expected = [], []  # held: (entry bar, entry price, shares); each exits at the next open
    for bar in _entry_bars(shifted, n):
        account = capital
        for entry_bar, entry_price, shares in held:
            mark = opens[entry_bar + 1] if entry_bar + 1 <= bar - 1 else closes[bar - 1]
            account += shares * (mark - entry_price)
        shares = account / 100.0
        expected.append((bar, shares))
        held.append((bar, opens[bar] if shifted else closes[bar], shares))
    assert [t.bar for t in trades] == [bar for bar, _ in expected]
    assert [t.shares for t in trades] == pytest.approx([shares for _, shares in expected], rel=1e-12)


def test_core_control_percent_market_entry_time_unset_keeps_share_count() -> None:
    """Pinned: 10% of the account at the setup bar's close (Wave D11: no EntryTime sizes like an
    explicit NextOpen entry; before, at the fill bar's open of 10). The account is the previous
    close's (RealTest S.Alloc): the prior position, bought at 10, marked at that close."""
    closes = _closes()
    trades, _ = _core_engaged(
        [_strategy(entry_time=None, qty_type="percent", quantity=0.1)], _frame({"A": closes}), BASE
    )
    shares, expected = 0.0, []
    for bar in range(1, N_BARS):
        shares = 0.1 * (100_000.0 + shares * (closes[bar - 1] - OPEN)) / closes[bar - 1]
        expected.append(shares)
    assert [t.bar for t in trades] == list(range(1, N_BARS))
    assert [t.shares for t in trades] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(("exit_time", "exit_bar"), [("next_open", 4), ("this_close", 3)])
@pytest.mark.parametrize("form", ["C < O", "(C < O) + 0 * Equity"])
def test_core_control_exit_rule_reads_exit_decision_bar(form: str, exit_time: str, exit_bar: int) -> None:
    """Entry at bar 2 from the row-1 signal; bar 3 closes down, so the exit is at bar 4's
    open (NextOpen reads the bar before the exit bar) or bar 3's close (ThisClose)."""
    sig = np.zeros(N_BARS)
    sig[1] = 1.0
    trades, _ = _core_engaged(
        [_strategy(entry_setup="sig > 0", exit_rule=form, exit_time=exit_time)],
        _frame({"A": _closes()}, sig=sig), BASE,
    )
    assert [(t.bar, t.exit) for t in trades] == [(2, exit_bar)]


# =====================================================================================
# LOOP-ONLY (the compiled core refuses every case below; not core coverage)
# =====================================================================================


@pytest.mark.parametrize("kind", list(FORMULAS))
def test_loop_only_next_close_formula_reads_setup_row(kind: str) -> None:
    _check_formula(kind, _loop_only, timing="next_close")


@pytest.mark.parametrize("timing", CORE_TIMINGS)
@pytest.mark.parametrize("kind", FLAT_SETUP_SKIPS)
def test_core_flat_setup_skip_takes_the_per_symbol_path(kind: str, timing: str) -> None:
    _, compiled = _check_formula(kind, _core_engaged, timing=timing)
    assert compiled.setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT


@pytest.mark.parametrize("kind", QTY_KINDS)
@pytest.mark.parametrize(
    ("options", "read_fill_bar"),
    [
        ({"full_rt_compatibility": True}, False),
        ({"use_library_data_block": True}, False),
    ],
    ids=["full_rt", "library_block"],
)
def test_core_realtest_profiles_default_quantity_to_setup_bar(options, read_fill_bar: bool, kind: str) -> None:
    _check_formula(kind, _core_engaged, timing="next_open", options=options, read_fill_bar=read_fill_bar)


def test_loop_only_setup_skip_batch_path_reads_setup_row() -> None:
    """More than max(64, n // 2) candidates send a FlatExpr SetupSkip through the batch path."""
    n, count = 8, 70
    closes = {f"S{k:02d}": _closes(n, phase=k) for k in range(count)}
    frame = _frame(closes)
    static, _ = _core_engaged([_strategy(setup_skip="C < O", max_positions=count)], frame, BASE)

    batch_calls: list[str] = []

    def profile(frame_, event, arg):
        if event == "call" and frame_.f_code.co_name == "_eval_runtime_batch_symbols":
            batch_calls.append(event)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        runtime, compiled = _loop_only(
            [_strategy(setup_skip="(C < O) + 0 * Equity", max_positions=count)], frame, BASE
        )
    finally:
        sys.setprofile(previous)
    assert compiled[0].setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_DEPENDENT
    assert batch_calls, "the symbol-batch SetupSkip path did not run"
    assert _entries(static) == _skip_oracle(closes, shifted=True)
    assert runtime == static


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_core_symbol_invariant_setup_skip_reads_setup_row(timing: str) -> None:
    """Every lookup is row-broadcast (``regime`` is the same for all symbols), so the
    FlatExpr runs once per bar on the symbol-invariant path."""
    overrides, options, shifted = TIMINGS[timing]
    regime = np.where(np.arange(N_BARS) % 2 == 0, 1.0, -1.0)
    frame = _frame(SKIP_CLOSES, regime=regime)
    opts = dict(BASE, **options)
    static, _ = _core_engaged([_strategy(setup_skip="regime < 0", max_positions=2, **overrides)], frame, opts)
    runtime, compiled = _core_engaged(
        [_strategy(setup_skip="(regime < 0) + 0 * Equity", max_positions=2, **overrides)], frame, opts
    )
    assert compiled[0].setup_skip_eval_mode == SETUP_SKIP_EVAL_MODE_SYMBOL_INVARIANT
    expected = sorted(
        (symbol, bar) for symbol in SKIP_CLOSES for bar in _entry_bars(shifted)
        if regime[_read_row(bar, shifted)] >= 0
    )
    assert _entries(static) == expected
    assert runtime == static


def test_core_decision_clock_flat_setup_skip_reads_setup_row() -> None:
    closes = {"A": _dtf_closes()}
    trades, _ = _core_engaged([_strategy(decision_timeframe="1w", setup_skip="(C < O) + 0 * Equity")],
                           _frame(closes), BASE)
    assert _entries(trades) == _skip_oracle(closes, shifted=True, bars=DTF_ENTRY_BARS)


# --- EntryScore formula and matrix, StrategyScore ---------------------------------------


@pytest.mark.parametrize("timing", ["next_open", "intraday", "this_close"])
@pytest.mark.parametrize(("form", "mode"), [("static", "creation_time"), ("formula", "creation_time")])
@pytest.mark.parametrize("sign", list(SCORE_SIGNS))
def test_loop_only_entry_score_ranks_on_setup_row(sign: str, form: str, mode: str, timing: str) -> None:
    _entry_score_case(_loop_only, form=form, sign=SCORE_SIGNS[sign], mode=mode, timing=timing)


def _score_strategies(**overrides: Any) -> list[AdvancedStrategy]:
    """Two strategies on one symbol: s1 prefers an up close, s2 a down close."""
    return [
        _strategy(name="s1", strategy_score="C + 0 * Equity", **overrides),
        _strategy(name="s2", strategy_score="20 - C + 0 * Equity", **overrides),
    ]


@pytest.mark.parametrize("timing", ["next_open", "intraday", "this_close"])
def test_loop_only_strategy_score_orders_on_setup_row(timing: str) -> None:
    overrides, options, shifted = TIMINGS[timing]
    closes = _closes()
    trades, compiled = _loop_only(_score_strategies(**overrides), _frame({"A": closes}), dict(BASE, **options))
    assert all(strategy.strategy_score_ast is not None for strategy in compiled)
    expected = sorted(
        ("s1" if closes[_read_row(bar, shifted)] > OPEN else "s2", bar) for bar in _entry_bars(shifted)
    )
    assert sorted((t.strategy, t.bar) for t in trades) == expected


@pytest.mark.parametrize(
    "form",
    ["if(C > O, 2, 1)", "if(C > O, 2, 1) + 0 * Equity", "if(C > O, 2, 1) + 0 * PositionSum(1)"],
    ids=["data", "data_runtime", "aggregate"],
)
def test_loop_only_data_max_setups_reads_setup_row(form: str) -> None:
    """A MaxSetups that reads bar data runs on the runtime path (it was once dropped at
    compile time) and caps the setups from the setup row's close."""
    closes = _closes()
    trades, compiled = _loop_only(
        [_strategy(max_positions=2, max_setups=form)],
        _frame({"A": closes, "B": closes}), BASE,
    )
    assert compiled[0].max_setups_fallback_ast is not None
    per_bar = [sum(t.bar == bar for t in trades) for bar in range(N_BARS)]
    assert per_bar == [0] + [2 if closes[bar - 1] > OPEN else 1 for bar in range(1, N_BARS)]


# --- Runtime EntrySetup (AST family) ----------------------------------------------------

RUNTIME_SETUP = "(sig > 0) and Extern(@combined, PositionSum(1)) >= 0"


@pytest.mark.parametrize("timing", ["next_open", "unset_prev_bar", "this_close", "unset_same_bar"])
@pytest.mark.parametrize("form", ["static", "runtime"])
def test_core_runtime_entry_setup_reads_setup_row(form: str, timing: str) -> None:
    """``sig`` is true on row 0 only: a shifted strategy enters once at bar 1 (never at
    bar 0, which has no setup bar); an unshifted one enters at bar 0."""
    overrides, options, shifted = TIMINGS[timing]
    sig = np.zeros(N_BARS)
    sig[0] = 1.0
    setup = "sig > 0" if form == "static" else RUNTIME_SETUP
    trades, compiled = _core_engaged([_strategy(entry_setup=setup, **overrides)],
                                  _frame({"A": _closes()}, sig=sig), dict(BASE, **options))
    assert (compiled[0].entry_setup_fallback_ast is not None) == (form == "runtime")
    assert [t.bar for t in trades] == [1 if shifted else 0]


@pytest.mark.parametrize("quantity", [QTY, QTY + " + equity * 0"], ids=["static_qty", "runtime_qty"])
@pytest.mark.parametrize("setup", ["sig > 0", RUNTIME_SETUP], ids=["static_setup", "runtime_setup"])
def test_core_unshifted_entry_setup_and_quantity_read_the_same_bar(setup: str, quantity: str) -> None:
    """use_prev_bar_for_entries=False, EntryTime unset: the size read bar 2's close for a fill at bar 2's open
    (look-ahead), so the run is refused (Wave Q4)."""
    sig = np.zeros(N_BARS)
    sig[2] = 1.0
    with pytest.raises(ValueError, match="quantity_expr read that bar"):
        _core_engaged(
            [_strategy(entry_setup=setup, entry_time=None, quantity_expr=quantity)],
            _frame({"A": _closes()}, sig=sig), dict(BASE, use_prev_bar_for_entries=False),
        )


# --- RealTest stripped SetupSkip exposure guard ------------------------------------------


@pytest.mark.parametrize("impl", ["runtime_fallback", "typed_fast"])
def test_stripped_setup_skip_exposure_guard_reads_setup_row(impl: str) -> None:
    """``NetExp > maxlongnetexposure`` is stripped into an allocator guard. A held 60%
    long in B keeps NetExp near 0.6; the cap is 0.5 on even rows and 2.0 on odd rows, so
    q (symbol A) may enter at bar t only when the setup row t - 1 is odd."""
    cap = np.where(np.arange(N_BARS) % 2 == 0, 0.5, 2.0)
    frame = _frame({"A": _closes(), "B": _closes()}, maxlongnetexposure=cap)
    hold = _strategy(name="hold", symbols=["B"], quantity=6000, exit_rule="False")
    q = _strategy(name="q", symbols=["A"], setup_skip="NetExp > maxlongnetexposure")
    options = dict(BASE, full_rt_compatibility=True, selector_mode="realtest", allocator_mode="realtest")
    # the core enforces the stripped guards too, except under the typed guard impl
    runner = _core_engaged if impl == "runtime_fallback" else _loop_only
    trades, compiled = runner([hold, q], frame, options)
    assert compiled[1].setup_skip_allocator_guards == ("maxlongnetexposure",)
    assert [t.bar for t in trades if t.strategy == "hold"] == [1]
    entered = [t.bar for t in trades if t.strategy == "q" and t.bar >= 2]
    assert entered == [bar for bar in range(2, N_BARS) if cap[bar - 1] >= 1.0]


@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_setup_score_extern_position_sum_keeps_its_symbol_filter(selector: str) -> None:
    """RES-4: ``Extern(@combined, PositionSum(1, symbol))`` in a SetupScore counts the
    candidate symbol's positions; it used to collapse to PosCount (every position), which
    ties the candidates and picks A instead of the less crowded B."""
    frame = _frame({"A": _closes(), "B": _closes()}, go=(np.arange(N_BARS) >= 1).astype(float))
    hold = _strategy(name="hold", symbols=["A"], exit_rule="False")
    q = _strategy(name="q", symbols=["A", "B"], exit_rule="False", entry_setup="go > 0",
                  setup_score="0 - Extern(@combined, PositionSum(1, symbol))")
    options = dict(BASE, selector_mode=selector, allocator_mode=selector,
                   allow_multi_strategy_same_symbol=True)
    trades, compiled = _loop_only([hold, q], frame, options)
    assert [(t.symbol, t.bar) for t in trades if t.strategy == "hold"][:1] == [("A", 1)]
    q_entries = [(t.symbol, t.bar) for t in trades if t.strategy == "q"]
    assert q_entries[0] == ("B", 2)


# --- Orders mode ---------------------------------------------------------------------------


def _next_bar_orders(strategy: AdvancedStrategy, options: dict[str, Any]):
    # 9 bars: the last real bar (8) closes up, the synthetic bar is flat (O = C)
    frame = _frame({"A": _closes(9)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return emit_next_bar_orders([strategy], frame, 100_000.0,
                                    dict({"liquidate_on_end": False, "bar_core": "off"}, **options))


@pytest.mark.parametrize(
    ("overrides", "options"),
    [
        ({"quantity_expr": QTY + " + equity * 0"}, {}),
        ({"quantity_expr": QTY + " + 0 * PositionSum(1)"}, {}),
        ({"quantity_expr": QTY + " + equity * 0", "entry_time": "intraday", "entry_limit": "C * 10"}, {}),
        ({"qty_final": QTY, "quantity": 1000}, {}),
        ({"quantity_expr": QTY}, {}),
        ({"quantity_expr": QTY + " + equity * 0", "allow_missing_bar": True}, {}),
    ],
    ids=["runtime", "runtime_ast", "runtime_intraday", "qty_final", "static", "clocked_runtime"],
)
def test_loop_only_orders_mode_setup_bar_size_is_determined(overrides, options) -> None:
    emitted = _next_bar_orders(_strategy(name="s", **overrides), options)
    assert "s" not in emitted.undetermined, emitted.undetermined
    entry = emitted.orders[(emitted.orders.strategy == "s") & (emitted.orders.action == "entry")]
    assert len(entry) == 1
    # sized on the last real bar (up) -> 10; the flat synthetic bar would give 20
    assert float(entry.quantity.iloc[0]) == pytest.approx(10.0)
    assert bool(entry.determined.iloc[0])


@pytest.mark.parametrize(
    ("overrides", "options"),
    [
        ({"quantity_expr": QTY + " + equity * 0", "entry_time": "this_close"}, {}),
        ({"quantity_expr": QTY + " + 0 * PositionSum(1)", "entry_time": "this_close"}, {}),
        ({"qty_final": QTY, "quantity": 1000, "entry_time": "this_close"}, {}),
    ],
    ids=["this_close_runtime", "this_close_runtime_ast", "this_close_qty_final"],
)
def test_loop_only_orders_mode_fill_bar_size_stays_undetermined(overrides, options) -> None:
    emitted = _next_bar_orders(_strategy(name="s", **overrides), options)
    assert emitted.undetermined.get("s") == "entry size is evaluated on the fill bar", emitted.undetermined


def test_loop_only_orders_mode_size_matches_the_real_next_bar_fill() -> None:
    """tests/test_orders_mode.py self-check pattern: emit on data ending at bar K - 1,
    then run through K + 1 with bar K opening at bar K - 1's close, and compare the
    emitted entry with bar K's real fill. Setup bar K - 1 = 4 closes up: 10 shares."""
    cut, n = 5, N_BARS
    frame = _frame({"A": _closes(n)})
    dates = pd.bdate_range("2024-01-02", periods=n)
    frame.loc[(dates[cut], "A"), "O"] = frame.loc[(dates[cut - 1], "A"), "C"]
    level = frame.index.get_level_values(0)
    strategy = _strategy(name="s", quantity_expr=QTY + " + equity * 0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        emitted = emit_next_bar_orders([strategy], frame[level < dates[cut]], 100_000.0,
                                       {"liquidate_on_end": False, "bar_core": "off"})
    full, _ = _loop_only([strategy], frame[level <= dates[cut + 1]], BASE)
    assert "s" not in emitted.undetermined, emitted.undetermined
    entry = emitted.orders[emitted.orders.action == "entry"]
    assert list(zip(entry.order_type, entry.boundary)) == [("market", "open")]
    fills = [t for t in full if t.bar == cut]
    assert len(fills) == 1
    assert float(entry.quantity.iloc[0]) == pytest.approx(fills[0].shares, rel=1e-9)
    assert fills[0].shares == pytest.approx(10.0)


# --- Perturbation for the loop-only formula kinds ----------------------------------------


def _two_symbol_perturbation():
    a = np.full(PERTURB_N, 9.0)
    b = np.full(PERTURB_N, 9.0)
    a[SETUP_ROW], b[FILL_ROW] = 11.0, 11.0  # A leads on the setup bar, B on the fill bar
    return _perturbation_frames({"A": a, "B": b}, {"A": 9.0, "B": 11.0}, {"A": 11.0, "B": 9.0})


def test_core_fill_bar_perturbation_is_invisible_flat_setup_skip() -> None:
    for kind in FLAT_SETUP_SKIPS:
        strategy = _strategy(entry_setup="sig > 0", **FORMULAS[kind][0])
        _assert_perturbation(_core_engaged, [strategy], _one_symbol_perturbation())


@pytest.mark.parametrize("mode", ["creation_time"])
def test_loop_only_fill_bar_perturbation_is_invisible_entry_score_formula(mode: str) -> None:
    strategy = _strategy(entry_setup="sig > 0", entry_score="C + 0 * Equity", quantity=10, max_positions=2)
    _assert_perturbation(_loop_only, [strategy], _two_symbol_perturbation(), capital=150.0,
                         options={"working_orders_mode": mode})


def test_loop_only_fill_bar_perturbation_is_invisible_strategy_score() -> None:
    _assert_perturbation(_loop_only, _score_strategies(entry_setup="sig > 0"), _one_symbol_perturbation())


def test_core_fill_bar_perturbation_is_invisible_runtime_entry_setup() -> None:
    strategy = _strategy(entry_setup="(sig > 0) and (C > O) and Extern(@combined, PositionSum(1)) >= 0")
    _assert_perturbation(_core_engaged, [strategy], _one_symbol_perturbation())


# --- Entry order-price anchor, resting-order stats, Orders-mode decision bar ----------------


def test_core_intraday_market_entry_anchors_order_price_on_setup_close() -> None:
    """An Intraday market order is placed before the open (RealTest: Intraday is NextOpen
    for market orders; OrderPrice is the last completed close), so percent sizing uses the
    setup bar's close. The open (5) sits below both closes so the fill-price clip does not bind."""
    closes = _closes()
    frame = _frame({"A": closes})
    frame["O"] = 5.0
    frame["L"] = 4.0
    trades, _ = _core_engaged(
        [_strategy(entry_time="intraday", qty_type="percent", quantity=0.1)], frame, BASE
    )
    assert [t.bar for t in trades] == list(range(1, N_BARS))
    shares = 0.0
    for t in trades:
        # 10% of the account at the setup close (RealTest S.Alloc): the prior position,
        # bought at the open of 5, marked at that close
        shares = 0.1 * (100_000.0 + shares * (closes[t.bar - 1] - 5.0)) / closes[t.bar - 1]
        assert t.shares == pytest.approx(shares, rel=1e-9), t


@pytest.mark.parametrize("selector", ["sequential", "realtest"])
@pytest.mark.parametrize("mode", ["creation_time"])
def test_loop_only_resting_order_runtime_quantity_sees_strategy_stats(mode: str, selector: str) -> None:
    """A resting order created after an earlier fill sizes a FlatExpr quantity with the
    strategy-period stats (StrategyEntries = 1), like its fallback twin."""
    close = np.asarray([[100.0, 200.0]] * 2 + [[100.0, 250.0]] + [[100.0, 200.0]] * 3)
    low = close.copy()
    low[2, 0] = 98.0   # the first order fills at bar 2
    low[3, 1] = 250.0  # the second (set up on bar 2) rests at its 249 limit
    low[4, 1] = 198.0  # and fills on bar 4
    entry = np.zeros_like(close, dtype=bool)
    entry[1, 0] = True
    entry[2, 1] = True
    shares = {}
    for form in ("10 + 5 * StrategyEntries + 0 * Equity", "10 + 5 * StrategyEntries + 0 * PositionSum(1)"):
        strategy = AdvancedStrategy(
            name="s", side="long", max_positions=2, qty_type="shares", quantity=1,
            entry_setup="entry", entry_limit="C - 1", entry_time="intraday",
            quantity_expr=form, exit_rule="False",
        )
        opens = close.copy()
        opens[3, 1] = 250.0  # above the limit: the order rests through bar 3
        matrices = {"O": opens, "H": np.maximum(opens, close) + 2.0, "L": low, "C": close,
                    "V": np.full_like(close, 1_000.0), "entry": entry,
                    "is_in_universe": np.ones_like(entry, dtype=bool)}
        options = {"use_prev_bar_for_entries": True, "timeframe": "1d", "working_orders_mode": mode,
                   "entry_order_days": 3, "qty_round_step": 0, "liquidate_on_end": False,
                   "selector_mode": selector, "bar_core": "off"}
        portfolio = compile_portfolio([strategy], matrices, options=options, initial_capital=100_000.0)
        state = run_simulation(portfolio, options=options)
        assert state.entry_bar_idx[0, 1] == 4
        shares[form] = float(state.shares[0, 1])
    flat, fallback = shares.values()
    assert flat == pytest.approx(fallback)


def test_loop_only_orders_mode_unshifted_entry_is_decided_on_the_synthetic_bar() -> None:
    """use_prev_bar_for_entries=False with no entry time reads the entry bar's close for an open fill: refused
    (Wave Q4), in Orders mode as in a backtest."""
    with pytest.raises(ValueError, match="use_prev_bar_for_entries=False without an explicit entry_time"):
        _next_bar_orders(_strategy(name="s", entry_time=None, quantity_expr=QTY),
                         {"use_prev_bar_for_entries": False})


REALTEST_ALLOCATOR = {"allocator_mode": "realtest", "selector_mode": "realtest"}


@pytest.mark.parametrize("selection", ["default", "turns"])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
@pytest.mark.parametrize("max_positions", [1, 2])
def test_core_realtest_allocator_honours_static_setup_skip(
     timing: str, max_positions: int, selection: str
) -> None:
    """A SetupSkip compiled to a matrix skips under the RealTest allocator too, at the
    setup row; a skipped setup frees its slot for the next one (with one slot, the
    symbol that closed up on the setup row takes it). The Python RealTest allocator
    used to replace the matrix value with the runtime callback's "no runtime
    SetupSkip" False, so it never skipped (SSG-3)."""
    overrides, options, shifted = TIMINGS[timing]
    opts = dict(BASE, **options, **REALTEST_ALLOCATOR,
                rt_selection_mode=selection)
    trades, compiled = _core_engaged(
        [_strategy(setup_skip="C < O", max_positions=max_positions, **overrides)],
        _frame(SKIP_CLOSES), opts,
    )
    assert compiled[0].setup_skip_matrix is not None
    assert _entries(trades) == _skip_oracle(SKIP_CLOSES, shifted=shifted)
    skip_all, _ = _core_engaged(
        [_strategy(setup_skip="1", max_positions=2, **overrides)], _frame(SKIP_CLOSES), opts
    )
    assert skip_all == []


def test_core_realtest_allocator_static_setup_skip_beside_runtime_setup_skip() -> None:
    """With a runtime SetupSkip in the book the callback runs for every strategy; the
    static strategy must keep its matrix value."""
    opts = dict(BASE, **REALTEST_ALLOCATOR)
    static = _strategy(name="static", symbols=["A"], setup_skip="C < O")
    runtime = _strategy(name="runtime", symbols=["B"], setup_skip="(C < O) + 0 * Equity")
    trades, compiled = _core_engaged([static, runtime], _frame(SKIP_CLOSES), opts)
    assert compiled[0].setup_skip_matrix is not None
    assert compiled[1].setup_skip_ast is not None
    assert sorted(_entries(trades)) == _skip_oracle(SKIP_CLOSES, shifted=True)


@pytest.mark.parametrize("selector", [{}, {"selector_mode": "realtest", "allocator_mode": "realtest"}],
                         ids=["sequential", "realtest"])
def test_core_varying_helper_does_not_scale_authored_max_positions(selector) -> None:
    """A varying ordinary helper does not change the authored position cap."""
    n = N_BARS
    multiplier = np.where(np.arange(n) % 2 == 0, 3.0, 1.0)
    closes = {name: _closes() for name in ("A", "B", "C")}
    trades, _ = _core_engaged(
        [_strategy(max_positions=1)],
        _frame(closes, max_positions_multiplier=multiplier),
        dict(BASE, **selector),
    )
    per_bar = [sum(t.bar == bar for t in trades) for bar in range(n)]
    assert per_bar == [0] + [1] * (n - 1)
