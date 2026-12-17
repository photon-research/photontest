"""Wave 8 review R7: the same-bar entry refusal (Wave Q4) follows hoisted cross-sectional aliases.

``use_prev_bar_for_entries=False`` without an EntryTime fills at the signal bar's open, so an entry
formula must not read that bar's High/Low/Close/Volume. ``#rank(C[1])`` reads only completed closes,
but after analysis hoists it to ``_xsec_<k>`` the check counted every generated alias (and every ``#``
aggregate) as a current-close read and refused it. A cross-sectional aggregate combines the same row of
every symbol, so it keeps its arguments' availability; ``#rank(C)`` is still refused.

Oracle: unshifted ``#rank(C[1])`` filled at the signal bar's open is the shifted (default) ``#rank(C)``
filled at the next open, on the Python loop (bar_core='off') and the Numba core (bar_core='auto').
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from photontest.engine.compiler import reads_unopened_bar  # noqa: E402
from test_entry_formula_timing import _closes, _frame, _run, _strategy, _trades  # noqa: E402

# Three symbols whose close order changes every bar, so the rank leader moves.
FRAME_CLOSES = {"A": _closes(), "B": _closes(phase=1), "C": 10.0 + _closes(phase=1) / 10}


@pytest.mark.parametrize(("formula", "unopened"), [
    ("#rank(C[1]) <= 1", False),
    ("#avg(C[1] - O[1]) > 0", False),
    ("#rank(C) <= 1", True),
    ("#rank(C[1] + V) <= 1", True),
    ("#avg(ma(C, 3)) > 0", True),
])
def test_cross_sectional_aggregate_keeps_its_arguments_availability(formula: str, unopened: bool) -> None:
    assert reads_unopened_bar(formula) is unopened


def test_generated_alias_follows_its_definition() -> None:
    assert reads_unopened_bar("_xsec_9 <= 1") is True  # no definition: still unopened
    assert reads_unopened_bar("_xsec_9 <= 1", generated={"_xsec_9": "#rank(C[1])"}) is False
    assert reads_unopened_bar("_xsec_9 <= 1", generated={"_xsec_9": "#rank(C)"}) is True
    assert reads_unopened_bar("_prn_50_5_ab_1 > 0") is True  # rolling helpers keep their series-function rule


def _entries(setup: str, use_prev: bool, bar_core: str):
    overrides = {} if use_prev else {"entry_time": None}
    result, paths, _ = _run([_strategy(entry_setup=setup, **overrides)], _frame(FRAME_CLOSES),
                            {"liquidate_on_end": True, "use_prev_bar_for_entries": use_prev}, bar_core=bar_core)
    assert paths == (["core"] if bar_core == "auto" else [None])
    return _trades(result)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_unshifted_rank_of_completed_closes_runs_and_matches_the_shifted_rank(bar_core: str) -> None:
    unshifted = _entries("#rank(C[1]) <= 1", use_prev=False, bar_core=bar_core)
    shifted = _entries("#rank(C) <= 1", use_prev=True, bar_core=bar_core)
    assert unshifted, "the rank entry must trade"
    assert [(t.symbol, t.bar, t.shares) for t in unshifted] == [(t.symbol, t.bar, t.shares) for t in shifted]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_unshifted_rank_of_the_current_close_is_still_refused(bar_core: str) -> None:
    with pytest.raises(ValueError, match="use_prev_bar_for_entries=False without an explicit entry_time"):
        _entries("#rank(C) <= 1", use_prev=False, bar_core=bar_core)


def test_rust_glue_refuses_the_unshifted_rank() -> None:
    """The Rust glue's same-bar check does not see the hoisted definitions, so it keeps refusing (Python runs it):
    Rust never runs this case differently."""
    pytest.importorskip("photon_rust_core")
    import copy

    from photontest.engine.run import run_backtest

    strategy = _strategy(entry_setup="#rank(C[1]) <= 1", entry_time=None)
    options = {"liquidate_on_end": True, "use_prev_bar_for_entries": False, "core": "rust"}
    result = run_backtest([copy.deepcopy(strategy)], _frame(FRAME_CLOSES), 100_000.0, options)
    items = result if isinstance(result, list) else [result]
    assert all(row.get("core_path") == "python"
               and "requires explicit EntryTime" in row["core_fallback"]["reason"] for row in items)
