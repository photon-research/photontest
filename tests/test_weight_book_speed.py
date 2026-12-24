"""Speed and memory of a weights book's backtest (S8): what the fold keeps.

A backtest's fold keeps the node outputs a Column item reads (trackers) and drops every other node's once its parent
has combined it; a run whose look-ahead check runs on the book gives them all (it compares every node's outputs, so a
leak names its node), each made only while it is compared. The outputs that are read do not change.
Synthetic bars, textbook rules (``tests/weight_tree_fixtures.py``).
"""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from photontest import causal_check, columns
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.feature_providers import (compute_feature_providers, load_feature_providers,
                                          normalize_feature_provider_specs)
from photontest.tree import _book
from tests.test_weight_tree import FIXTURES, _panel

BOOK = ("book_open", "book_close")
EVERY = {"book_open", "book_close", "trend_open", "trend_close", "swing_open", "swing_close"}


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())
    causal_check._PASSED.clear()
    yield
    causal_check._PASSED.clear()


@pytest.fixture
def kept(monkeypatch):
    """The outputs each fold of the run returned (the full run, then each look-ahead rerun)."""
    found, fold = [], _book._fold

    def spy(*args, **kwargs):
        out = fold(*args, **kwargs)
        found.append(set(out))
        return out

    monkeypatch.setattr(_book, "_fold", spy)
    return found


def _compute(target, outs, options=None, check=None, symbols=("AAA", "BBB", "CCC", "DDD"), **panel):
    cache, mats = _panel(symbols=symbols, **panel)
    specs = [Column(f"{FIXTURES}:{target}", out=name, alias=f"T_{name}", causal_check=check) for name in outs]
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": specs}),
                                    engine_mode="backtest")
    return compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options=options or {})[0]


def test_a_backtest_fold_keeps_only_the_outputs_the_run_reads(kept):
    read = _compute("SAMPLE", BOOK)  # default causal_check (None): off in backtest, keeps read outputs only
    assert kept == [set(BOOK)]
    kept.clear()
    explicit_off = _compute("SAMPLE", BOOK, check="off")
    assert kept == [set(BOOK)]
    kept.clear()
    every = _compute("SAMPLE", BOOK, check="on")
    assert set(read) == set(explicit_off) == set(every) == {"T_book_open", "T_book_close"}
    for name in read:
        assert np.array_equal(read[name], every[name], equal_nan=True), name
        assert np.array_equal(explicit_off[name], every[name], equal_nan=True), name


def test_a_tracker_keeps_the_node_it_reads(kept):
    read = _compute("SAMPLE", (*BOOK, "trend_open", "trend_close"))
    assert kept == [{*BOOK, "trend_open", "trend_close"}]
    every = _compute("SAMPLE", (*BOOK, "trend_open", "trend_close"), check="on")
    for name in read:
        assert np.array_equal(read[name], every[name], equal_nan=True), name


def test_a_checked_backtest_keeps_every_output(kept):
    _compute("SAMPLE", BOOK, check="on")
    assert len(kept) > 1 and all(item == EVERY for item in kept)  # the full run and each rerun


@pytest.mark.parametrize("live", (False, True))
def test_a_check_never_holds_every_nodes_outputs(live):
    """The check of a 40-node book needs little more memory than its fold, not several sets of its 82 outputs."""
    rows, symbols = 400, tuple(f"S{number:03d}" for number in range(100))
    outputs = rows * len(symbols) * 8 * 82
    options = {"weights_log": [], "_weights_full_check": True} if live else {}  # live: the daily check

    def peak(check):
        tracemalloc.start()
        try:
            given = _compute("WIDE", BOOK, options if check == "on" else {}, check, n=rows, symbols=symbols)
            return given, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    plain, fold = peak("off")
    checked, check = peak("on")
    for name in plain:
        assert np.array_equal(plain[name], checked[name], equal_nan=True), name
    assert check - fold < 1.25 * outputs, (check - fold) / outputs


@pytest.mark.parametrize("workers", (1, 2))
def test_a_leak_no_book_target_shows_is_caught_and_names_its_node(workers):
    with pytest.raises(causal_check.CausalCheckError, match="output 'n7_close'.*cut test"):
        _compute("WIDE_PEEK", BOOK, {"fold_workers": workers}, "on")
