"""Wave Q8: a held position whose bar touches both its stop and its target on a doji (close ==
open) must exit. The bar gives no order of the touches, so the default ambiguity takes the stop;
RealTest leaves the position open (native receipt 02f044c1), a breached stop that never exits."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(close1: float, *, bar_core: str, side: str = "long", **opts):
    o = np.asarray([[100.0], [100.0], [100.0]])
    h = np.asarray([[100.5], [112.0], [100.5]])
    low = np.asarray([[99.5], [88.0], [99.5]])
    c = np.asarray([[100.0], [close1], [100.0]])
    entry = np.zeros((3, 1), dtype=bool)
    entry[0, 0] = True
    mats = {"O": o, "H": h, "L": low, "C": c, "V": np.full((3, 1), 1e6),
            "is_in_universe": np.ones((3, 1), dtype=bool), "entry": entry,
            "false_mat": np.zeros((3, 1), dtype=bool)}
    stop, target = ("95.0", "105.0") if side == "long" else ("105.0", "95.0")
    strategy = AdvancedStrategy(name="s", side=side, entry_setup="entry", setup_score="1",
                                exit_rule="false_mat", exit_stop=stop, exit_limit=target,
                                max_positions=1, qty_type="shares", quantity=1.0)
    portfolio = compile_portfolio([strategy], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=1_000.0, symbols=["AAA"])
    state = run_simulation(portfolio, selector_mode="sequential", options={"bar_core": bar_core, **opts})
    assert state.core_path == ("core" if bar_core == "auto" else None)
    return [(t["exit_date"], t["exit_kind"], t["exit_price"]) for t in state.trades[0]]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("side", ["long", "short"])
def test_doji_touching_stop_and_target_exits_at_the_stop(bar_core, side):
    stop = 95.0 if side == "long" else 105.0
    assert _run(100.0, bar_core=bar_core, side=side) == [(1, "stop", stop)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_explicit_ambiguity_choices_keep_their_doji_outcome(bar_core):
    assert _run(100.0, bar_core=bar_core, ambiguity_mode="neither") == []
    assert _run(100.0, bar_core=bar_core, ambiguity_mode="target") == [(1, "limit", 105.0)]
    assert _run(100.0, bar_core=bar_core, ambiguity_mode="stop") == [(1, "stop", 95.0)]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_bar_shape_outcomes_are_unchanged(bar_core):
    assert _run(101.0, bar_core=bar_core) == [(1, "stop", 95.0)]
    assert _run(99.0, bar_core=bar_core) == [(1, "limit", 105.0)]
