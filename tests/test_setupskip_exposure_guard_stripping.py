"""SetupSkip exposure-cap clauses (``NetExp > maxlongnetexposure``) and where they run.

The compiler strips such a clause into ``setup_skip_allocator_guards`` only when the
RealTest allocator enforces it (selector_mode="realtest" with weight exposure,
full_rt_compatibility or use_library_data_block). Every other run keeps the clause in
the runtime SetupSkip. Before this rule the clause was stripped for any options and
silently dropped outside the enforcing runs.

A stripped guard reads the cap at the row the runtime SetupSkip reads: the setup row
when unclocked, the entry source row (per symbol) when clocked.

Frame: open 10, close alternating 11/9. ``hold`` keeps 6000 shares of B (NetExp about
0.6 of 100k); ``q`` buys 1 share of A, holds one bar, and may enter only while
NetExp <= cap.
"""
from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options

N_BARS = 10
OPEN = 10.0
BASE = {"liquidate_on_end": True}
GUARD = "NetExp > maxlongnetexposure"
ALTERNATING_CAP = np.where(np.arange(N_BARS) % 2 == 0, 0.5, 2.0)

# name: (options, guard stripped into the allocator)
CONFIGS: dict[str, tuple[dict[str, Any], bool]] = {
    "sequential": ({}, False),
    "sequential_full_rt": ({"full_rt_compatibility": True}, False),
    "realtest": ({"selector_mode": "realtest"}, False),
    "realtest_alias": ({"allocator_mode": "realtest"}, False),
    "realtest_full_rt": ({"selector_mode": "realtest", "full_rt_compatibility": True}, True),
    "realtest_alias_full_rt": ({"allocator_mode": "realtest", "full_rt_compatibility": True}, True),
    "realtest_weight": ({"selector_mode": "realtest", "exposure_mode": "weight"}, True),
    "realtest_library": ({"selector_mode": "realtest", "use_library_data_block": True}, True),
}


def _frame(closes: dict[str, np.ndarray], **broadcast: np.ndarray) -> pd.DataFrame:
    """One (date, symbol) frame; a NaN close marks a missing bar (all fields NaN)."""
    n = len(next(iter(closes.values())))
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = []
    for symbol, close in closes.items():
        close = np.asarray(close, dtype=float)
        part = pd.DataFrame(
            {"O": OPEN, "H": 12.0, "L": 8.0, "C": close, "V": 1e6},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]),
        )
        part.loc[~np.isfinite(close), ["O", "H", "L", "C", "V"]] = np.nan
        parts.append(part)
    frame = pd.concat(parts).sort_index()
    for name, values in broadcast.items():
        frame[name] = np.repeat(np.asarray(values, dtype=float), len(closes))
    return frame


def _closes() -> np.ndarray:
    return np.where(np.arange(N_BARS) % 2 == 0, 11.0, 9.0)


def _strategy(**overrides: Any) -> AdvancedStrategy:
    fields: dict[str, Any] = dict(
        name="q", side="long", entry_setup="C > 0", entry_time="next_open",
        exit_rule="BarsHeld >= 1", exit_time="next_open",
        qty_type="shares", quantity=1, max_positions=1,
    )
    fields.update(overrides)
    return AdvancedStrategy(**fields)


def _pair(setup_skip: str, q_symbols=("A",), **q_overrides: Any) -> list[AdvancedStrategy]:
    hold = _strategy(name="hold", symbols=["B"], quantity=6000, exit_rule="False")
    q = _strategy(symbols=list(q_symbols), setup_skip=setup_skip, **q_overrides)
    return [hold, q]


def _run(strategies, frame, options):
    """``run_backtest``; returns sorted (strategy, symbol, entry bar) and the compiled strategies."""
    compiled: list[Any] = []
    real = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        compiled.append(portfolio)
        return real(portfolio, **kwargs)

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(
                copy.deepcopy(strategies), frame, 100_000.0, dict(BASE, **options)
            )
    finally:
        run_module.run_simulation = real
    items = result if isinstance(result, list) else [result]
    entries = sorted(
        (str(item.get("strategy_name")), str(t["symbol"]), int(t["entry_date"]))
        for item in items
        if item.get("strategy_name") != "PORTFOLIO"
        for t in item["trades"]
    )
    return entries, compiled[0].strategies


def _bars(entries, name: str = "q", symbol: str | None = None, start: int = 0) -> list[int]:
    return [
        bar for strategy, sym, bar in entries
        if strategy == name and (symbol is None or sym == symbol) and bar >= start
    ]


def _guards(stripped: bool) -> tuple[str, ...]:
    return ("maxlongnetexposure",) if stripped else ()


# --- C1: strip only where the allocator enforces the guard -----------------------------


@pytest.mark.parametrize("config", list(CONFIGS))
def test_constant_cap_blocks_every_entry(config: str) -> None:
    """NetExp (0.6) is always above the 0.5 cap, so q never enters, whatever the run.
    Outside the enforcing runs the clause used to be stripped and dropped (q entered
    every bar)."""
    options, stripped = CONFIGS[config]
    frame = _frame({"A": _closes(), "B": _closes()}, maxlongnetexposure=np.full(N_BARS, 0.5))
    entries, compiled = _run(_pair(GUARD), frame, options)
    assert compiled[1].setup_skip_allocator_guards == _guards(stripped)
    assert _bars(entries, "hold") == [1]
    assert _bars(entries) == []


@pytest.mark.parametrize("config", list(CONFIGS))
def test_constant_cap_matches_literal_threshold(config: str) -> None:
    """The data-item cap and the literal ``NetExp > 0.5`` give the same trades."""
    options, _ = CONFIGS[config]
    frame = _frame({"A": _closes(), "B": _closes()}, maxlongnetexposure=np.full(N_BARS, 0.5))
    via_cap, _ = _run(_pair(GUARD), frame, options)
    literal, _ = _run(_pair("NetExp > 0.5"), frame, options)
    assert via_cap == literal


@pytest.mark.parametrize("config", list(CONFIGS))
def test_alternating_cap_allows_entries_only_on_high_cap_setup_rows(config: str) -> None:
    """The cap is 0.5 on even rows and 2.0 on odd rows; q enters at bar t only when its
    setup row t - 1 has the high cap, in every run."""
    options, stripped = CONFIGS[config]
    frame = _frame({"A": _closes(), "B": _closes()}, maxlongnetexposure=ALTERNATING_CAP)
    entries, compiled = _run(_pair(GUARD), frame, options)
    assert compiled[1].setup_skip_allocator_guards == _guards(stripped)
    assert _bars(entries, start=2) == [
        bar for bar in range(2, N_BARS) if ALTERNATING_CAP[bar - 1] >= 1.0
    ]


def test_portfolio_compiled_for_the_allocator_refuses_a_run_that_drops_the_guard() -> None:
    """A guard stripped for a RealTest run must not run under another selector, where
    it would be dropped silently."""
    options = validate_photon_options({"selector_mode": "realtest", "full_rt_compatibility": True})
    closes = np.tile(_closes()[:, None], (1, 2))
    matrices = {
        "O": np.full_like(closes, OPEN), "H": np.full_like(closes, 12.0),
        "L": np.full_like(closes, 8.0), "C": closes, "V": np.full_like(closes, 1e6),
        "maxlongnetexposure": np.full_like(closes, 0.5),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portfolio = compile_portfolio([_strategy(setup_skip=GUARD)], matrices, options, 100_000.0)
    assert portfolio.strategies[0].setup_skip_allocator_guards == ("maxlongnetexposure",)
    with pytest.raises(ValueError, match="exposure-cap guards are not enforced"):
        run_simulation(portfolio, selector_mode="sequential", options=options)


# --- A clocked strategy reads the stripped cap at its source row -------------------

CLOCKED_OPTIONS = {"full_rt_compatibility": True, "selector_mode": "realtest", "allocator_mode": "realtest"}


def test_carried_clock_stripped_guard_reads_source_row() -> None:
    """allow_missing_bar gives q entry source rows (t - 1 on a complete frame). The
    stripped guard must read the cap there, like the unclocked setup row, not at t."""
    frame = _frame({"A": _closes(), "B": _closes()}, maxlongnetexposure=ALTERNATING_CAP)
    options = dict(CLOCKED_OPTIONS)
    entries, compiled = _run(_pair(GUARD, allow_missing_bar=True), frame, options)
    assert compiled[1].setup_skip_allocator_guards == ("maxlongnetexposure",)
    assert compiled[1].entry_source_rows is not None
    assert _bars(entries, "hold") == [1]
    assert _bars(entries, start=2) == [
        bar for bar in range(2, N_BARS) if ALTERNATING_CAP[bar - 1] >= 1.0
    ]


def test_carried_clock_stripped_guard_reads_per_symbol_source_row() -> None:
    """A has no bar at row 4, so its row-3 decision is carried to bar 5, while C's bar 5
    comes from row 4. At bar 5, A reads the high cap (row 3) and may enter; C reads the
    low cap (row 4) and may not. One strategy trades both, so the caps are per
    (strategy, symbol)."""
    a_closes = _closes()
    a_closes[4] = np.nan
    frame = _frame({"A": a_closes, "B": _closes(), "C": _closes()}, maxlongnetexposure=ALTERNATING_CAP)
    options = dict(CLOCKED_OPTIONS)
    strategies = _pair(GUARD, q_symbols=("A", "C"), allow_missing_bar=True, max_positions=2)
    entries, compiled = _run(strategies, frame, options)
    assert compiled[1].setup_skip_allocator_guards == ("maxlongnetexposure",)
    assert np.ndim(compiled[1].entry_source_rows) == 2

    def _expected(closes: np.ndarray) -> list[int]:
        """Entry bars whose source row (the last bar with data before it) has the high cap."""
        available = np.flatnonzero(np.isfinite(closes))
        return [
            bar for bar in range(2, N_BARS)
            if np.isfinite(closes[bar]) and ALTERNATING_CAP[available[available < bar].max()] >= 1.0
        ]

    assert _expected(a_closes) == [2, 5, 6, 8]
    assert _expected(_closes()) == [2, 4, 6, 8]
    assert _bars(entries, symbol="A", start=2) == _expected(a_closes)
    assert _bars(entries, symbol="C", start=2) == _expected(_closes())
