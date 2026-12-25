"""In-market order accounting on the compiled core: stop and limit candidates without a finite
order price take no slot (the only behaviour since 0.10.0), and SetupSkip's NetExp
and OrderNetExp read the orders only under setupskip_netexp_source order_only. Bar-level parity
with rewinds over the materialization corpus family, and next-bar Orders output."""
from __future__ import annotations

import dataclasses
import functools

import pandas as pd
import pytest

from tests import engine_cases as corpus
from tests.depth import seeds


@pytest.mark.parametrize("seed", seeds(11))
def test_next_bar_orders_on_the_core_with_in_market_order_accounting(seed: int, monkeypatch) -> None:
    from tests.test_orders_mode import self_check
    import photontest.engine.run as run_module

    def build():
        strategies, frame, options, _ = corpus.materialization_case(seed, "subset_a")
        options = {**options, "bar_core": "auto", "liquidate_on_end": False}
        return [dataclasses.replace(st) for st in strategies], frame, options

    _, frame, options, capital = corpus.materialization_case(seed, "subset_a")
    # MaxEntries counts fills separately from pending orders: a carried order can
    # reach its price after the group's period allowance has already been used.
    fill_time_capped = frozenset(
        name for group in options.get("stats_groups", [])
        if group.get("max_entries") is not None for name in group["strategies"]
    )
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    # cuts inside the analysis window (the backtest's rows start there)
    first = int(dates.searchsorted(pd.Timestamp(options.get("analysis_start") or dates[0]))) + 1
    cuts = sorted({int(first + f * (len(dates) - 3 - first)) for f in (0.2, 0.5, 0.8)})
    paths = []
    original = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "run_simulation", capture)
        # Compare a known scheduled bar; inferred intraday periods may be uncertain.
        checked = [self_check(build, capital, cut, next_timestamp=dates[cut],
                              fill_time_capped_strategies=fill_time_capped) for cut in cuts]
    assert paths and not any(paths)
    assert sum(orders is not None for orders in checked) >= 2


@pytest.mark.parametrize("value", [3, 1.25, -0.0, 0.0, float("inf"), -float("inf"), float("nan")])
@pytest.mark.parametrize("constant_first", [True, False])
def test_scalar_plane_survives_expression_and_program_lists(value, constant_first):
    import numpy as np
    from photontest.engine.driver import _build_matrix_stack

    scalar = np.asarray(float(value), np.float64)
    constant = np.broadcast_to(scalar, (3, 2))
    dense = np.arange(6, dtype=np.float64).reshape(3, 2)
    mats = {"Constant": constant, "constant": constant, "Dense": dense}
    names = ["CONSTANT", "Dense"] if constant_first else ["Dense", "CONSTANT"]
    stack_names, stack, *_ = _build_matrix_stack(mats)
    item = stack[stack_names.index("Constant")]
    assert item.strides == (0, 0) and np.shares_memory(item, scalar)


def test_scalar_runtime_quantity_score_and_exit_match_dense():
    import numpy as np
    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from photontest.engine.results import build_results
    from photontest.engine.state_digest import state_digest
    from tests.test_engine_futures_roll import _mats

    results = []
    for broadcast in (True, False):
        mats, d, n = _mats(d=12, n=2)
        for name, value in (("Qty", 2.), ("Score", 1.), ("Hold", 2.)):
            mats[name] = (np.broadcast_to(np.asarray(value), (d, n)) if broadcast
                          else np.full((d, n), value))
            mats[name.lower()] = mats[name]
        strategy = AdvancedStrategy(name="constant", side="long", entry_setup="entry", qty_type="shares",
                                    quantity=2., quantity_expr="Qty + OrderSum(1)", setup_score="Score",
                                    exit_rule="bars_held >= Hold", max_positions=2)
        portfolio = compile_portfolio([strategy], mats, initial_capital=100000.,
                                      options={"use_prev_bar_for_entries": False})
        state = run_simulation(portfolio, options={"liquidate_on_end": True})
        assert state.trades[0]
        results.append(state_digest(build_results(state, portfolio), state.account_ledger_events))
    assert len(set(results)) == 1
