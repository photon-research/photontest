"""Prelisting-Breadth-1 (KNOWN_BUGS): a symbol has no bars before it lists, so a cross-sectional count does not see it,
even when its value and filter fill missing rows (NoNaN). Rust follows that on the base clock and on a Weekly Extern
alike; Python counts the padded rows of its dense matrix (strict xfail)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

LISTS = 30  # B lists on the 31st business day


def _frame():
    dates = pd.bdate_range("2024-01-01", periods=80)
    parts = []
    for sym, start in (("A", 0), ("B", LISTS)):
        c = 100. + np.arange(len(dates) - start)
        parts.append(pd.DataFrame(dict(date=dates[start:], symbol=sym, O=c, H=c + 1, L=c - 1, C=c, V=1e6)))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _entries(core, setup):
    strategy = AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1",
                                qty_type="shares", quantity=1, max_positions=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategy, _frame(), 1e6, {"timeframe": "1d", "core": core})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [t["entry_date"] for t in result["trades"]]


SETUPS = ["#Count(NoNaN(C, 1), NoNaN(C, 1)) == 1", "Extern(~Weekly, #Count(NoNaN(C, 1), NoNaN(C, 1))) == 1",
          "#Rank(1, True) == 1"]  # a constant value and filter: A ranks alone until B lists


@pytest.mark.parametrize("setup, last", [
    # base: the count is 1 through bar 29, so the last next-open entry is bar 30
    (SETUPS[0], LISTS),
    # weekly: the first complete week shows from bar 5; B's listing week (bars 30-34) still reads the week before it,
    # so setups run through bar 33 and the last entry is bar 34
    (SETUPS[1], LISTS + 4),
    # rank: A is rank 1 of 1 through bar 29, then 1.5 of 2 (DECISIONS 530)
    (SETUPS[2], LISTS),
], ids=["base", "weekly", "rank"])
def test_a_symbol_counts_in_a_breadth_only_once_it_lists(setup, last):
    entries = _entries("rust_only", setup)
    assert entries and max(entries) == last  # only A counts before B lists; both after


@pytest.mark.xfail(strict=True, reason="Prelisting-Breadth-1: Python counts B's padded rows before it lists")
@pytest.mark.parametrize("setup", SETUPS, ids=["base", "weekly", "rank"])
def test_python_counts_a_symbol_before_it_lists(setup):
    assert _entries("python", setup)
