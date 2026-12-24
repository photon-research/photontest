"""A3c: an entry sized from a NaN or infinite Quantity is refused as ``qty_nonfinite``, on every core.

Before A3c such an entry was refused like a zero-share one (``qty_zero_after_sizing``, ``zero_sizing`` under the
RealTest allocator), so a broken Quantity looked like a small account. Now its refused-entry row says
``qty_nonfinite`` and each strategy's result carries ``nonfinite_quantity`` (count, first 10 symbols, first date),
with or without ``include_refused_entries``. The entry is still skipped exactly as a zero-share one: fills, trades,
equity and T.Reason do not change. A Quantity that rounds to zero keeps its old label.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _simulate

CAPITAL = 100_000.
DATES = pd.bdate_range("2024-01-01", periods=10)
CORES = ("loop", "numba", "rust")
SELECTORS = ("realtest", "sequential")
BAD = {"nan": "(pow(10, 400) - pow(10, 400))", "inf": "pow(10, 400)"}
# precomputed: a static formula (the compiled quantity matrix); runtime: it reads the account (evaluated per order)
PATHS = {"precomputed": "{}", "runtime": "{} + 0 * Equity"}
ZERO_LABELS = {"zero_sizing", "qty_zero_after_sizing"}


def _frame():
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product([DATES, ["A", "B"]], names=["date", "symbol"]))
    # A closes below 100 on bars 3 and 5: its entries on bars 4 and 6 size from the bad Quantity
    frame.loc[(DATES[[3, 5]], "A"), ["O", "H", "L", "C"]] = [98., 99., 97., 98.]
    return frame


def _strategies(bad_value, entry="market", **extra):
    fields = dict(name="Q", side="long", entry_setup="True", exit_rule="BarsHeld >= 1", qty_type="shares",
                  quantity=10., max_positions=2, setup_score="-C",
                  quantity_expr=f"if(C < 100, {bad_value}, 10)")
    if entry == "limit":
        fields["entry_limit"] = "C * 0.9"  # never touched: a working order sized at its creation
    else:
        fields["entry_time"] = "next_open"
    fields.update(extra)
    return [AdvancedStrategy(**fields)]


def _run(core, strategies, selector, frame=None, **extra):
    frame = _frame() if frame is None else frame
    options = dict(selector_mode=selector, allocator_mode=selector, qty_round_step=0, liquidate_on_end=True,
                   entry_order_days=3, **extra)
    if core == "rust":
        rows = run_backtest(strategies, frame, CAPITAL, {**options, "core": "rust"})
        rows = rows if isinstance(rows, list) else [rows]
        assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
        return rows
    result, state, _ = _simulate(strategies, frame,
                                 {**options, "core": "python", "bar_core": "off" if core == "loop" else "auto"},
                                 CAPITAL)
    if core == "numba":
        assert state.core_path == "core", state.core_path
    return result if isinstance(result, list) else [result]


def _refused(rows):
    return [(row["date"], row["symbol"], row["reason_code"], row["cap_name"]) for row in rows[-1]["refused_entries"]]


def _book(rows):
    return [(row["trades"], row["equity_curve"]) for row in rows]


@pytest.mark.parametrize("entry", ["market", "limit"])
@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("bad", sorted(BAD))
@pytest.mark.parametrize("core", CORES)
def test_nan_qty_reason(core, bad, path, selector, entry):
    if core == "rust" and selector == "sequential" and entry == "limit":
        pytest.skip("the Rust core runs the sequential selector with market orders only (Python fallback)")
    bad_value = PATHS[path].format(BAD[bad])
    zero_value = PATHS[path].format("0")
    reported = _run(core, _strategies(bad_value, entry), selector, include_refused_entries=True)
    zero = _run(core, _strategies(zero_value, entry), selector, include_refused_entries=True)
    # the same refusals as a zero Quantity on the same bars, under the new label
    expected = [(date, symbol, code, "qty_nonfinite" if cap in ZERO_LABELS else cap)
                for date, symbol, code, cap in _refused(zero)]
    assert _refused(reported) == expected
    refusals = [row for row in expected if row[3] == "qty_nonfinite"]
    assert len(refusals) == (2 if entry == "market" else 1)  # a resting limit order holds the cell
    assert reported[0]["nonfinite_quantity"] == {"count": len(refusals), "symbols": ["A"],
                                                 "first_date": refusals[0][0]}
    # recorded without the refused-entry report too
    plain = _run(core, _strategies(bad_value, entry), selector)
    assert plain[0]["nonfinite_quantity"] == reported[0]["nonfinite_quantity"]
    assert "refused_entries" not in plain[-1]


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("bad", sorted(BAD))
def test_nan_qty_results_unchanged(bad, selector):
    # fills, trades and equity are those of a Quantity that is 0 on the same bars, on every core
    books = {core: _book(_run(core, _strategies(BAD[bad]), selector)) for core in CORES}
    zero = _book(_run("loop", _strategies("0"), selector))
    assert len(zero[0][0]) == 16  # two entries of A skipped
    assert all(book == zero for book in books.values())


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("core", CORES)
def test_zero_qty_reason_unchanged(core, selector):
    rows = _run(core, _strategies("0"), selector, include_refused_entries=True)
    labels = [cap for *_, cap in _refused(rows)]
    assert labels == ["zero_sizing" if selector == "realtest" else "qty_zero_after_sizing"] * 2
    assert all("nonfinite_quantity" not in row for row in rows)


@pytest.mark.parametrize("selector", SELECTORS)
def test_nan_qty_t_reason(selector):
    # T.Reason after a skipped entry reads what it read for a zero-share skip (zero_quantity keeps the latest
    # reason); qty_nonfinite never reaches the latest-trade-reason mapping (which raises on unknown kinds)
    skip = dict(entry_skip="T.Reason == 99")
    reported = _run("loop", _strategies(BAD["nan"], **skip), selector, include_refused_entries=True)
    zero = _run("loop", _strategies("0", **skip), selector, include_refused_entries=True)
    assert _book(reported) == _book(zero)
    assert [cap for *_, cap in _refused(reported)] == ["qty_nonfinite"] * 2


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("bad", sorted(BAD))
@pytest.mark.parametrize("core", CORES)
def test_nan_qty_exit_unaffected(core, bad, selector):
    # A NaN or infinite partial-exit quantity fires the exits it fired before A3c (origin/main 10be60af0 on the
    # loop and the Rust core): half on the first exit bar, the rest (a non-finite ExitQty closes in full) on the next.
    dates = pd.bdate_range("2024-01-01", periods=8)
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="X", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                                exit_rule="BarsHeld >= 1", exit_qty=f"if(BarsHeld == 2, {BAD[bad]}, 0.5)",
                                qty_type="shares", quantity=100.)
    rows = _run(core, [strategy], selector, frame=frame)
    assert [(t["entry_date"], t["exit_date"], t["shares"]) for t in rows[0]["trades"]] == [(1, 2, 50.), (1, 3, 50.)]
    assert "nonfinite_quantity" not in rows[0]


def test_rts_cli_prints_one_line_per_strategy(monkeypatch, capsys):
    import json
    import sys
    from types import ModuleType, SimpleNamespace

    from photontest.cli import main

    report = {"count": 2, "symbols": ["A", "B"], "first_date": "2024-01-05 00:00:00"}
    rows = [{"strategy_name": "Q", "nonfinite_quantity": report}, {"strategy_name": "R"},
            {"strategy_name": "PORTFOLIO"}]

    def run_rts(path, *, mode, file_bindings, output_dir, data, engine_options):
        return SimpleNamespace(mode=mode, results=rows, tables={}, artifact_paths={}, data_used=None, spy=None)

    execution = ModuleType("photontest.realtest_execution")
    execution.run_rts = run_rts
    monkeypatch.setitem(sys.modules, "photontest.realtest_execution", execution)
    assert main(["-test", "book.rts"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if "NaN" in line]
    assert lines == ["Q: 2 entries skipped: Quantity was NaN or infinite (first 2024-01-05 00:00:00, symbols A, B)"]
    assert main(["-test", "book.rts", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["nonfinite_quantity"] == {"Q": report}
