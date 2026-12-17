import pytest
import numpy as np
import numpy.testing as npt

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import codes
from photontest.engine.driver import _build_matrix_stack, run_simulation
from photontest.engine.allocator import allocate_entries_sequential
from photontest.engine.compiler import compile_portfolio
from photontest.engine.exits import eval_flatexpr_batch_symbols, eval_flatexpr_scalar


def test_engine_setupskip_static_compilation_gates_allocator():
    d, n = 1, 2
    matrices = {
        "C": np.ones((d, n), dtype=np.float64),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "skip": np.asarray([[True, False]], dtype=np.bool_),
    }
    strat = AdvancedStrategy(
        name="s1",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        setup_skip="skip",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )
    portfolio = compile_portfolio(
        strategies=[strat],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0,
    )
    state_active = np.zeros((1, n), dtype=np.bool_)
    state_pend_entry = np.zeros((1, n), dtype=np.bool_)
    state_exited_this_bar = np.zeros((1, n), dtype=np.bool_)
    state_was_active_prev_close = np.zeros((1, n), dtype=np.bool_)
    max_positions = np.asarray([10], dtype=np.int32)
    pending_count_by_strat = np.zeros(1, dtype=np.int32)
    max_setups = np.asarray([100], dtype=np.int32)
    stats_group_members = np.zeros((0, 1), dtype=bool)
    stats_group_max_same_symbol = np.zeros((0,), dtype=np.int32)
    sched_mask, sched_reason, _sched_score = allocate_entries_sequential(
        bar=0,
        entry_signals=np.asarray(portfolio.entry_signals_packed, dtype=np.bool_),
        setup_scores=portfolio.setup_scores_packed.dense(),
        setup_skip_packed=np.asarray(portfolio.setup_skip_packed, dtype=np.bool_),
        extern_deps_ids=np.full((1, 1), -1, dtype=np.int32),
        extern_deps_counts=np.zeros(1, dtype=np.int32),
        is_in_universe=np.asarray(matrices["is_in_universe"], dtype=np.bool_),
        state_active=state_active,
        state_pend_entry=state_pend_entry,
        state_exited_this_bar=state_exited_this_bar,
        state_was_active_prev_close=state_was_active_prev_close,
        max_positions=max_positions,
        pending_count_by_strat=pending_count_by_strat,
        max_setups=max_setups,
        stats_group_members=stats_group_members,
        stats_group_max_same_symbol=stats_group_max_same_symbol,
        block_same_bar_reentry=False,
        entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=False,
        sides=np.ones(1, dtype=np.int32),
        allow_opposite_same_sym=False,
    )
    assert sched_mask.shape == (1, n)
    assert not bool(sched_mask[0, 0])
    assert bool(sched_mask[0, 1])
    assert int(sched_reason[0, 0]) == int(codes.REJ_SETUP_SKIP)
    assert int(sched_reason[0, 1]) == int(codes.REJ_NONE)


def test_setupskip_batch_eval_matches_scalar_loop_for_symbol_dependent_ast():
    d, n = 1, 3
    matrices = {
        "C": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "O": np.asarray([[1.0, 3.0, 5.0]], dtype=np.float64),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
    }
    strat = AdvancedStrategy(
        name="s1",
        side="long",
        entry_setup="true",
        exit_rule="false",
        setup_score="1",
        setup_skip="(NetExp > 0) & (O > 2)",
        max_positions=10,
        qty_type="shares",
        quantity=1.0,
    )
    portfolio = compile_portfolio(
        strategies=[strat],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0,
    )
    flat = portfolio.strategies[0].setup_skip_ast
    assert flat is not None
    _, matrix_stack, _ = _build_matrix_stack(matrices)
    batch = eval_flatexpr_batch_symbols(
        flat.node_ops,
        flat.node_values,
        flat.node_children,
        flat.node_matrix_ids,
        0,
        n,
        0,
        np.nan,
        matrix_stack,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        10000.0,
        10000.0,
        0.0,
    )
    scalar = np.asarray(
        [
            eval_flatexpr_scalar(
                flat.node_ops,
                flat.node_values,
                flat.node_children,
                flat.node_matrix_ids,
                0,
                j,
                0,
                np.nan,
                matrix_stack,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                0,
                10000.0,
                10000.0,
                0.0,
            )
            for j in range(n)
        ],
        dtype=np.float64,
    )
    npt.assert_allclose(batch, scalar, equal_nan=True)


def test_setupskip_net_exposure_reads_the_decision_close() -> None:
    """A3: SetupSkip NetExp values the held position at the decision close (300 of a 400 account: 310/400 <= 1),
    with or without setupskip_uses_prev_close_equity. Before, the default read the open (910/1000) and the option
    mixed open marks with the previous close's equity (910/400 > 1, skipped)."""
    d, n = 2, 2
    o = np.asarray([[100.0, 10.0], [300.0, 10.0]], dtype=np.float64)
    hold_entry = np.zeros((d, n), dtype=np.bool_)
    hold_entry[0, 0] = True
    gate_entry = np.zeros((d, n), dtype=np.bool_)
    gate_entry[1, 1] = True
    false_mat = np.zeros((d, n), dtype=np.bool_)
    matrices = {
        "O": o,
        "H": o.copy(),
        "L": o.copy(),
        "C": o.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "hold_entry": hold_entry,
        "gate_entry": gate_entry,
        "false_mat": false_mat,
    }

    hold = AdvancedStrategy(
        name="hold",
        side="long",
        entry_setup="hold_entry",
        exit_rule="false_mat",
        setup_score="1",
        max_positions=1,
        qty_type="shares",
        quantity=3.0,
    )
    gate = AdvancedStrategy(
        name="gate",
        side="long",
        entry_setup="gate_entry",
        exit_rule="false_mat",
        setup_score="1",
        setup_skip="NetExp > 1.0",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )

    portfolio = compile_portfolio(
        strategies=[hold, gate],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=400.0,
    )

    state_default = run_simulation(portfolio, selector_mode="sequential", options={})
    state_prev_close = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"setupskip_uses_prev_close_equity": True},
    )

    for state in (state_default, state_prev_close):
        assert bool(state.active[1, 1])
        assert state.shares[1, 1] == pytest.approx(1.0)


def test_setupskip_at_fill_rechecks_after_prior_same_bar_fill() -> None:
    matrices = {
        "O": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "H": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "L": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "C": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "is_in_universe": np.ones((1, 2), dtype=np.bool_),
        "entry_sig": np.ones((1, 2), dtype=np.bool_),
        "false_mat": np.zeros((1, 2), dtype=np.bool_),
    }

    strat = AdvancedStrategy(
        name="gate",
        side="long",
        entry_setup="entry_sig",
        exit_rule="false_mat",
        setup_score="1",
        setup_skip="NetExp > 0.5",
        max_positions=2,
        qty_type="percent",
        quantity=0.6,
    )

    portfolio = compile_portfolio(
        strategies=[strat],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
    )

    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "max_long_net_exposure": float("inf"),
            "max_net_exposure": float("inf"),
            "max_gross_exposure": float("inf"),
        },
    )

    assert bool(state.active[0, 0])
    assert state.shares[0, 0] == pytest.approx(6.0)
    assert not bool(state.active[0, 1])
    assert state.shares[0, 1] == pytest.approx(0.0)


def test_order_only_setupskip_at_shifted_fill_uses_current_candidate_not_global_pending() -> None:
    matrices = {
        "O": np.asarray([[100.0, 100.0], [100.0, 100.0]], dtype=np.float64),
        "H": np.asarray([[100.0, 100.0], [100.0, 100.0]], dtype=np.float64),
        "L": np.asarray([[100.0, 100.0], [100.0, 100.0]], dtype=np.float64),
        "C": np.asarray([[100.0, 100.0], [100.0, 100.0]], dtype=np.float64),
        "is_in_universe": np.ones((2, 2), dtype=np.bool_),
        "entry_source": np.asarray([[True, False], [False, False]], dtype=np.bool_),
        "entry_target": np.asarray([[False, True], [False, False]], dtype=np.bool_),
        "false_mat": np.zeros((2, 2), dtype=np.bool_),
    }

    source = AdvancedStrategy(
        name="source",
        side="long",
        entry_setup="entry_source",
        entry_stop="C * 10",
        exit_rule="false_mat",
        setup_score="20",
        max_positions=1,
        qty_type="percent",
        quantity=0.30,
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="entry_target",
        entry_stop="C",
        exit_rule="false_mat",
        setup_score="10",
        setup_skip="NetExp > 0.25",
        max_positions=1,
        qty_type="percent",
        quantity=0.20,
    )

    portfolio = compile_portfolio(
        [source, target],
        matrices,
        options={"use_prev_bar_for_entries": True, "working_orders_mode": "creation_time"},
        initial_capital=1000.0,
        symbols=["AAA", "BBB"],
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "working_orders_mode": "creation_time",
            "setupskip_netexp_source": "order_only",
            "max_long_net_exposure": float("inf"),
            "max_net_exposure": float("inf"),
            "max_gross_exposure": float("inf"),
        },
    )

    assert not bool(state.active[0, 0])
    assert bool(state.active[1, 1])
    assert state.shares[1, 1] == pytest.approx(2.0)


def test_setupskip_rechecks_during_realtest_allocation_after_prior_same_bar_accepts() -> None:
    matrices = {
        "O": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "H": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "L": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "C": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "is_in_universe": np.ones((1, 3), dtype=np.bool_),
        "entry_a": np.asarray([[True, False, False]], dtype=np.bool_),
        "entry_b": np.asarray([[False, True, False]], dtype=np.bool_),
        "entry_c": np.asarray([[False, False, True]], dtype=np.bool_),
        "false_mat": np.zeros((1, 3), dtype=np.bool_),
    }

    strategies = [
        AdvancedStrategy(
            name="A",
            side="long",
            entry_setup="entry_a",
            exit_rule="false_mat",
            setup_score="1",
            max_positions=1,
            qty_type="percent",
            quantity=0.6,
        ),
        AdvancedStrategy(
            name="B",
            side="long",
            entry_setup="entry_b",
            exit_rule="false_mat",
            setup_score="1",
            max_positions=1,
            qty_type="percent",
            quantity=0.6,
        ),
        AdvancedStrategy(
            name="C",
            side="long",
            entry_setup="entry_c",
            exit_rule="false_mat",
            setup_score="1",
            setup_skip="NetExp > 1.0",
            max_positions=1,
            qty_type="percent",
            quantity=0.1,
        ),
    ]

    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
        symbols=["AAA", "BBB", "CCC"],
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "max_long_net_exposure": float("inf"),
            "max_net_exposure": float("inf"),
            "max_gross_exposure": float("inf"),
            "trace_strategies": ["A", "B", "C"],
        },
    )

    alloc_c = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "C"
    )
    candidate_c = next(cand for cand in alloc_c["candidates"] if cand["symbol_index"] == 2)

    assert bool(state.active[0, 0])
    assert bool(state.active[1, 1])
    assert not bool(state.active[2, 2])
    assert candidate_c["scheduled"] is False
    assert candidate_c["setup_skip"] is True
    assert candidate_c["reason"] == "setup_skip_or_nonfinite_or_active"
    assert candidate_c["setup_skip_net_exp_before"] == pytest.approx(1.2)
    assert candidate_c["setup_skip_long_exp_before"] == pytest.approx(1.2)
    assert candidate_c["setup_skip_short_exp_before"] == pytest.approx(0.0)

    candidate_b = next(
        cand
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "B"
        for cand in rec["candidates"]
        if cand["symbol_index"] == 1
    )
    assert candidate_b["scheduled"] is True
    assert candidate_b["setup_skip_net_exp_before"] == pytest.approx(0.6)


def test_ordersum_symbol_filter_does_not_collapse_to_pendingcount_during_realtest_allocation() -> None:
    matrices = {
        "O": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "H": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "L": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "C": np.asarray([[100.0, 100.0, 100.0]], dtype=np.float64),
        "is_in_universe": np.ones((1, 3), dtype=np.bool_),
        "entry_sig": np.ones((1, 3), dtype=np.bool_),
        "false_mat": np.zeros((1, 3), dtype=np.bool_),
        "score": np.asarray([[3.0, 2.0, 1.0]], dtype=np.float64),
    }

    strategy = AdvancedStrategy(
        name="gate",
        side="long",
        entry_setup="entry_sig",
        exit_rule="false_mat",
        setup_score="score",
        setup_skip="Combined(PositionSum(side < 0, symbol) + OrderSum(side < 0, symbol))",
        max_positions=3,
        qty_type="percent",
        quantity=0.03,
    )

    portfolio = compile_portfolio(
        [strategy],
        matrices,
        options={
            "use_prev_bar_for_entries": False,
            "working_orders_mode": "creation_time",
            "allow_opposite_same_sym": True,
        },
        initial_capital=1000.0,
        symbols=["AAA", "BBB", "CCC"],
    )
    assert portfolio.strategies[0].setup_skip_fallback_ast is not None

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "allow_opposite_same_sym": True,
            "max_long_net_exposure": float("inf"),
            "max_net_exposure": float("inf"),
            "max_gross_exposure": float("inf"),
            "trace_strategies": ["gate"],
            "working_orders_mode": "creation_time",
        },
    )

    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "gate"
    )
    candidates = {int(cand["symbol_index"]): cand for cand in alloc["candidates"]}

    assert bool(state.active[0, 0])
    assert bool(state.active[0, 1])
    assert bool(state.active[0, 2])
    assert set(candidates) == {0, 1, 2}
    assert all(cand["scheduled"] is True for cand in candidates.values())
    assert all(cand["setup_skip"] is False for cand in candidates.values())


def test_realtest_scheduled_entries_do_not_recheck_setupskip_at_fill_after_slippage() -> None:
    matrices = {
        "O": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "H": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "L": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "C": np.asarray([[100.0, 100.0]], dtype=np.float64),
        "is_in_universe": np.ones((1, 2), dtype=np.bool_),
        "entry_sig": np.ones((1, 2), dtype=np.bool_),
        "false_mat": np.zeros((1, 2), dtype=np.bool_),
    }

    strat = AdvancedStrategy(
        name="gate",
        side="long",
        entry_setup="entry_sig",
        exit_rule="false_mat",
        setup_score="1",
        setup_skip="NetExp > 0.9",  # the candidate counts: 0.45, then 0.45 + 0.45
        max_positions=2,
        qty_type="percent",
        quantity=0.45,
    )

    portfolio = compile_portfolio(
        strategies=[strat],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=1000.0,
        symbols=["AAA", "BBB"],
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "trace_strategies": ["gate"],
            "slippage_bps": 20.0,
            "max_long_net_exposure": float("inf"),
            "max_net_exposure": float("inf"),
            "max_gross_exposure": float("inf"),
        },
    )

    fills = [
        rec for rec in state.allocator_trace
        if rec.get("event_type") == "fill"
    ]

    assert bool(state.active[0, 0])
    assert bool(state.active[0, 1])
    assert state.shares[0, 0] == pytest.approx(4.5)
    assert state.shares[0, 1] == pytest.approx(4.5)
    assert [rec.get("outcome") for rec in fills] == ["filled", "filled"]


def test_realtest_allocator_stripped_maxlongnetexposure_counts_the_candidate_order() -> None:
    # native o10_netexp_original (5637c821): NetExp includes the candidate's own order, so BIG
    # (0.95 + 0.10 > 1) is skipped and SMALL (0.95 + 0.04) enters
    d, n = 4, 3
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 2] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True
    target_entry[1, 1] = True
    score = np.zeros((d, n), dtype=np.float64)
    score[1, 0] = 2.0
    score[1, 1] = 1.0
    qty = np.zeros((d, n), dtype=np.float64)
    qty[1, 0] = 0.10
    qty[1, 1] = 0.04

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "score": score,
        "qty": qty,
        "maxlongnetexposure": np.ones((d, n), dtype=np.float64),
        "basemaxexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }

    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=0.95,
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="score",
        setup_skip="NetExp > maxlongnetexposure",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="qty",
    )

    portfolio = compile_portfolio(
        strategies=[seed, target],
        matrices=matrices,
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True, "selector_mode": "realtest",
        },
        initial_capital=1000.0,
        symbols=["BIG", "SMALL", "SEED"],
    )
    assert portfolio.strategies[1].setup_skip_ast is None
    assert portfolio.strategies[1].setup_skip_matrix is None

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True,
            "trace_strategies": ["target"],
            "allow_multi_strategy_same_symbol": True,
            "enable_leverage": True,
            "max_leverage": 2.0,
            "max_gross_exposure": float("inf"),
        },
    )

    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "target"
        and rec.get("bar") == 2
    )
    candidates = {int(cand["symbol_index"]): cand for cand in alloc["candidates"]}

    assert candidates[0]["scheduled"] is False
    assert bool(state.active[1, 0]) is False
    assert bool(state.active[1, 1]) is True


def test_realtest_allocator_can_keep_netexp_guard_without_duplicate_continuous_cap() -> None:
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 1] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "maxlongnetexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }
    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=0.85,  # 0.85 + the candidate's 0.10 stays inside the cap of 1
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="1",
        setup_skip="NetExp > maxlongnetexposure",
        max_positions=1,
        qty_type="percent",
        quantity=0.10,
    )
    portfolio = compile_portfolio(
        strategies=[seed, target],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False, "full_rt_compatibility": True, "selector_mode": "realtest"},
        initial_capital=1000.0,
        symbols=["TARGET", "SEED"],
    )
    assert portfolio.strategies[1].setup_skip_ast is None
    assert portfolio.strategies[1].setup_skip_allocator_guards == ("maxlongnetexposure",)

    base_options = {
        "use_prev_bar_for_entries": False,
        "full_rt_compatibility": True,
        "trace_strategies": ["target"],
        "allow_multi_strategy_same_symbol": True,
        "enable_leverage": True,
        "max_leverage": 2.0,
        "max_gross_exposure": float("inf"),
        "max_long_net_exposure": float("inf"),
        "max_short_net_exposure": float("inf"),
        "exposure_mode": "weight",
    }
    result = run_simulation(
        portfolio,
        selector_mode="realtest",
        options=base_options,
    )

    allocation = next(
        rec
        for rec in result.allocator_trace
        if rec.get("event_type") == "allocation" and rec.get("strategy") == "target"
        and rec.get("candidates")
    )
    target = allocation["candidates"][0]

    assert target["reason"] == "scheduled"
    assert target["scheduled"] is True


def test_realtest_allocator_uses_resolved_maxlongnetexposure_for_stripped_precandidate_setupskip() -> None:
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 1] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "maxlongnetexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }

    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="shares",
        quantity=11.0,
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="1",
        setup_skip="NetExp > maxlongnetexposure",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
    )

    portfolio = compile_portfolio(
        strategies=[seed, target],
        matrices=matrices,
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True, "selector_mode": "realtest",
        },
        initial_capital=1000.0,
        symbols=["TARGET", "SEED"],
    )
    assert portfolio.strategies[1].setup_skip_ast is None
    assert portfolio.strategies[1].setup_skip_matrix is None
    assert portfolio.strategies[1].setup_skip_allocator_guards == ("maxlongnetexposure",)

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True,
            "trace_strategies": ["target"],
            "allow_multi_strategy_same_symbol": True,
            "enable_leverage": True,
            "max_leverage": 2.0,
            "max_gross_exposure": float("inf"),
        },
    )

    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "target"
        and rec.get("bar") == 2
    )
    candidate = alloc["candidates"][0]

    assert candidate["scheduled"] is False
    assert candidate["setup_skip"] is True
    assert candidate["reason"] == "setup_skip_or_nonfinite_or_active"
    assert candidate["setup_skip_net_exp_before"] == pytest.approx(1.1)
    assert bool(state.active[1, 0]) is False


def test_realtest_allocator_order_only_setupskip_netexp_ignores_open_positions() -> None:
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 1] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "maxlongnetexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }
    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="shares",
        quantity=11.0,
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="1",
        setup_skip="NetExp > maxlongnetexposure",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
    )
    portfolio = compile_portfolio(
        strategies=[seed, target],
        matrices=matrices,
        options={"use_prev_bar_for_entries": False, "full_rt_compatibility": True, "selector_mode": "realtest"},
        initial_capital=1000.0,
        symbols=["TARGET", "SEED"],
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True,
            "trace_strategies": ["target"],
            "allow_multi_strategy_same_symbol": True,
            "enable_leverage": True,
            "max_leverage": 2.0,
            "max_gross_exposure": float("inf"),
            "max_long_net_exposure": float("inf"),
            "max_short_net_exposure": float("inf"),
            "setupskip_netexp_source": "order_only",
        },
    )
    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "target"
        and rec.get("bar") == 2
    )
    candidate = alloc["candidates"][0]

    assert candidate["scheduled"] is True
    assert candidate["setup_skip"] is False
    assert bool(state.active[1, 0]) is True


def test_full_rt_compatibility_does_not_apply_stripped_maxlong_cap_to_unguarded_strategy() -> None:
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 1] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True
    qty = np.zeros((d, n), dtype=np.float64)
    qty[1, 0] = 0.10

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "qty": qty,
        "maxlongnetexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }

    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=0.95,
    )
    unguarded = AdvancedStrategy(
        name="unguarded",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="qty",
    )

    portfolio = compile_portfolio(
        strategies=[seed, unguarded],
        matrices=matrices,
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True, "selector_mode": "realtest",
        },
        initial_capital=1000.0,
        symbols=["TARGET", "SEED"],
    )
    assert portfolio.strategies[1].setup_skip_allocator_guards == ()

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True,
            "trace_strategies": ["unguarded"],
            "allow_multi_strategy_same_symbol": True,
            "enable_leverage": True,
            "max_leverage": 2.0,
            "max_gross_exposure": float("inf"),
        },
    )

    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "unguarded"
        and rec.get("bar") == 2
    )
    candidate = alloc["candidates"][0]

    assert candidate["scheduled"] is True
    assert bool(state.active[1, 0]) is True


def test_realtest_allocator_does_not_turn_basemaxexposure_into_implicit_net_cap() -> None:
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    seed_entry = np.zeros((d, n), dtype=np.bool_)
    seed_entry[0, 1] = True
    target_entry = np.zeros((d, n), dtype=np.bool_)
    target_entry[1, 0] = True
    qty = np.zeros((d, n), dtype=np.float64)
    qty[1, 0] = 0.10

    matrices = {
        "O": prices.copy(),
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "is_in_universe": np.ones((d, n), dtype=np.bool_),
        "seed_entry": seed_entry,
        "target_entry": target_entry,
        "qty": qty,
        "maxlongnetexposure": np.full((d, n), 1.5, dtype=np.float64),
        "basemaxexposure": np.ones((d, n), dtype=np.float64),
        "maxshortnetexposure": np.ones((d, n), dtype=np.float64),
    }

    seed = AdvancedStrategy(
        name="seed",
        side="long",
        entry_setup="seed_entry",
        exit_rule="false",
        setup_score="1",
        max_positions=1,
        qty_type="shares",
        quantity=11.0,
    )
    target = AdvancedStrategy(
        name="target",
        side="long",
        entry_setup="target_entry",
        exit_rule="false",
        setup_score="1",
        setup_skip="NetExp > maxlongnetexposure",
        max_positions=1,
        qty_type="percent",
        quantity=0.01,
        quantity_expr="qty",
    )

    portfolio = compile_portfolio(
        strategies=[seed, target],
        matrices=matrices,
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True, "selector_mode": "realtest",
        },
        initial_capital=1000.0,
        symbols=["TARGET", "SEED"],
    )
    assert portfolio.strategies[1].setup_skip_ast is None
    assert portfolio.strategies[1].setup_skip_matrix is None

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "use_prev_bar_for_entries": False,
            "full_rt_compatibility": True,
            "trace_strategies": ["target"],
            "allow_multi_strategy_same_symbol": True,
            "enable_leverage": True,
            "max_leverage": 2.0,
            "max_gross_exposure": float("inf"),
        },
    )

    alloc = next(
        rec
        for rec in state.allocator_trace
        if rec.get("event_type") == "allocation"
        and rec.get("strategy") == "target"
        and rec.get("bar") == 2
    )
    candidate = alloc["candidates"][0]

    assert candidate["scheduled"] is True
    assert bool(state.active[1, 0]) is True


def test_realtest_allocator_honours_a_static_setup_skip() -> None:
    # SSG-3: a data-only SetupSkip compiles to a matrix; the RealTest allocator's runtime
    # SetupSkip callback returned False for it and overrode the matrix, so the skip had no
    # effect. The static value now applies beside the runtime one.
    d, n = 4, 2
    prices = np.full((d, n), 100.0, dtype=np.float64)
    volume = np.full((d, n), 1_000_000.0, dtype=np.float64)
    volume[:, 1] = 10_000.0
    matrices = {"O": prices.copy(), "H": prices.copy(), "L": prices.copy(), "C": prices.copy(),
                "V": volume, "adv": volume.copy(), "is_in_universe": np.ones((d, n), dtype=np.bool_)}
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="O > 0", setup_skip="adv < 30000",
                                exit_rule="false", setup_score="1", max_positions=2,
                                qty_type="shares", quantity=1.0)
    portfolio = compile_portfolio(strategies=[strategy], matrices=matrices,
                                  options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0, symbols=["LIQ", "THIN"])
    assert portfolio.strategies[0].setup_skip_matrix is not None
    state = run_simulation(portfolio, selector_mode="realtest", options={"liquidate_on_end": False})
    assert state.active[0].tolist() == [True, False]
