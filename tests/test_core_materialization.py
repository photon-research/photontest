"""In-market order accounting on the compiled core: stop and limit candidates without a finite
order price take no slot (the only behaviour since 0.10.0), and SetupSkip's NetExp
and OrderNetExp read the orders only under setupskip_netexp_source order_only. Bar-level parity
with rewinds over the materialization corpus family, and next-bar Orders output."""
from __future__ import annotations

import dataclasses
import functools

import pandas as pd
import pytest

from photontest.engine.core import corpus
from photontest.engine.core.harness import run_parity
from tests.depth import seeds


@pytest.mark.parametrize("seed", seeds(11))
@pytest.mark.parametrize("family", corpus._MATERIALIZATION_FAMILIES)
def test_kernel_matches_loop_with_in_market_order_accounting(family: str, seed: int) -> None:
    report = run_parity(functools.partial(corpus.materialization_case, seed, family), rewind_splits=2)
    assert report.mismatch is None, report.mismatch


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
    assert paths and all(path == "core" for path in paths)
    assert sum(orders is not None for orders in checked) >= 2


@pytest.mark.parametrize("seed", seeds(11))
@pytest.mark.parametrize("family", corpus._TC_RELEASE_FAMILIES)
def test_kernel_matches_loop_with_the_thisclose_release(family: str, seed: int) -> None:
    """An entry order that ended unfilled frees its reservation for its bar's ThisClose
    candidates: the release pass, its cap-book and category release and its close batch."""
    report = run_parity(functools.partial(corpus.thisclose_release_case, seed, family), rewind_splits=2)
    assert report.mismatch is None, report.mismatch


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", corpus._LIBRARY_ALIAS_FAMILIES)
def test_kernel_matches_loop_with_library_items_in_another_case(family: str, seed: int) -> None:
    """CanTrade / cantrade: case-only spellings of one library array are one matrix."""
    report = run_parity(functools.partial(corpus.library_alias_case, seed, family), rewind_splits=2)
    assert report.mismatch is None, report.mismatch


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", corpus._EXIT_MA_FAMILIES)
def test_kernel_matches_loop_with_imported_ma_in_exit_rules(family: str, seed: int) -> None:
    """rt_ma in a runtime exit rule: eval_scalar's per-symbol post-process, read at the bar."""
    report = run_parity(functools.partial(corpus.exit_ma_case, seed, family), rewind_splits=2)
    assert report.mismatch is None, report.mismatch


def test_matrix_names_differing_only_in_case_are_one_matrix_only_when_one_array() -> None:
    import numpy as np

    from photontest.engine.core.exprs import ExprTable
    from photontest.engine.core.program import Unsupported

    shared = np.ones((3, 2))
    table = ExprTable({"CanTrade": shared, "cantrade": shared, "VolRank": np.ones((3, 2)),
                       "volrank": np.ones((3, 2))}, 3, 2, {}, {}, np.zeros((0, 1), np.bool_), 1)
    assert table.matrix("CANTRADE") == table.matrix("cantrade") == table.matrix("CanTrade")
    with pytest.raises(Unsupported):
        table.matrix("VolRank")


@pytest.mark.parametrize("value", [3, 1.25, -0.0, 0.0, float("inf"), -float("inf"), float("nan")])
@pytest.mark.parametrize("constant_first", [True, False])
def test_scalar_plane_survives_expression_and_program_lists(value, constant_first):
    import numpy as np
    from photontest.engine.core.exprs import ExprTable
    from photontest.engine.core.program import _row_list
    from photontest.engine.driver import _build_matrix_stack

    scalar = np.asarray(float(value), np.float64)
    constant = np.broadcast_to(scalar, (3, 2))
    dense = np.arange(6, dtype=np.float64).reshape(3, 2)
    mats = {"Constant": constant, "constant": constant, "Dense": dense}
    table = ExprTable(mats, 3, 2, {}, {}, np.zeros((0, 1), np.bool_), 1)
    names = ["CONSTANT", "Dense"] if constant_first else ["Dense", "CONSTANT"]
    slots = {name: table.matrix(name)[1] for name in names}
    assert table.matrix("constant")[1] == slots["CONSTANT"]
    # The core densifies it so every program keeps one compiled kernel type
    # (tests/test_core_warmup.py); the broadcast saves memory before the core.
    pool = _row_list(table.vals)
    assert pool._numba_type_.item_type.layout == "C"
    packed = pool[slots["CONSTANT"]]
    assert packed.shape == (3, 2) and packed.flags.c_contiguous and not packed.flags.writeable
    assert packed.tobytes() == np.full((3, 2), float(value), np.float64).tobytes()
    assert pool[slots["Dense"]].tobytes() == dense.tobytes()
    stack_names, stack, *_ = _build_matrix_stack(mats)
    item = stack[stack_names.index("Constant")]
    assert item.strides == (0, 0) and np.shares_memory(item, scalar)


def test_dense_expression_pool_retains_contiguous_layout():
    import numpy as np
    from photontest.engine.core.exprs import ExprTable
    from photontest.engine.core.program import _row_list

    source = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    table = ExprTable({"Dense": source}, 3, 2, {}, {}, np.zeros((0, 1), np.bool_), 1)
    table.matrix("Dense")
    pool = _row_list(table.vals)
    assert pool._numba_type_.item_type.layout == "C"
    assert pool[0].dtype == np.float64 and pool[0].flags.c_contiguous
    assert not pool[0].flags.writeable
    assert pool[0].tobytes() == source.astype(np.float64).tobytes()


def test_scalar_runtime_quantity_score_and_exit_match_dense_and_loop(monkeypatch):
    import numpy as np
    from photontest import AdvancedStrategy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from photontest.engine.results import build_results
    from photontest.engine.state_digest import state_digest
    from photontest.engine.core import program
    from tests.test_engine_futures_roll import _mats

    original = program.build_program
    pools = []
    def capture(loc):
        result = original(loc)
        pools.append(result.X_VALS)
        return result
    monkeypatch.setattr(program, "build_program", capture)
    results = []
    for broadcast, bar_core in ((True, "off"), (True, "auto"), (False, "auto")):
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
        state = run_simulation(portfolio, options={"bar_core": bar_core, "liquidate_on_end": True})
        assert state.core_path == ("core" if bar_core == "auto" else None)
        assert state.trades[0]
        results.append(state_digest(build_results(state, portfolio), state.account_ledger_events))
    assert len(set(results)) == 1
    assert pools[0]._numba_type_.item_type.layout == pools[1]._numba_type_.item_type.layout == "C"
