from __future__ import annotations

import numpy as np
import pytest

import photontest.engine.driver as driver_module
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _matrices() -> dict[str, np.ndarray]:
    price = np.full((4, 2), 100.0)
    return {
        "O": price.copy(),
        "H": price.copy(),
        "L": price.copy(),
        "C": price.copy(),
        "V": np.full((4, 2), 1_000_000.0),
        "is_in_universe": np.ones((4, 2), dtype=np.bool_),
        "leader_signal": np.asarray(
            [[True, False], [False, False], [False, False], [False, False]],
            dtype=np.bool_,
        ),
        "follower_signal": np.asarray(
            [[False, False], [False, True], [False, False], [False, False]],
            dtype=np.bool_,
        ),
    }


def _strategy(name: str, signal: str, **kwargs) -> AdvancedStrategy:
    setup_score = kwargs.pop("setup_score", "1")
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup=signal,
        exit_rule="false",
        setup_score=setup_score,
        max_positions=2,
        qty_type="shares",
        quantity=1.0,
        **kwargs,
    )


@pytest.mark.parametrize(
    "scope,stats_groups",
    [
        ("@Leader", None),
        ("@Leaders", {"Leaders": {"members": ["Leader"]}}),
        ("@combined", None),
    ],
)
def test_scoped_positionsum_reads_filled_positions_only(scope, stats_groups):
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal",
        setup_skip=f"Extern({scope}, PositionSum(1)) == 0",
    )
    portfolio = compile_portfolio(
        [leader, follower],
        _matrices(),
        options={
            "use_prev_bar_for_entries": False,
            "allow_multi_strategy_same_symbol": True,
            "stats_groups": stats_groups or {},
        },
        initial_capital=100_000.0,
    )
    state = run_simulation(portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0})
    assert bool(state.active[0, 0])
    assert bool(state.active[1, 1])


def test_scoped_positionsum_symbol_filter_checks_only_current_symbol():
    matrices = _matrices()
    matrices["follower_signal"][1, :] = True
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal",
        setup_skip="Extern(@Leader, PositionSum(1, Symbol)) > 0",
    )
    portfolio = compile_portfolio(
        [leader, follower], matrices,
        options={"use_prev_bar_for_entries": False, "allow_multi_strategy_same_symbol": True},
        initial_capital=100_000.0,
    )
    state = run_simulation(portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0})
    assert not bool(state.active[1, 0])
    assert bool(state.active[1, 1])


def test_scoped_positionsum_reuses_filled_snapshot_but_ordersum_sees_new_order():
    matrices = _matrices()
    matrices["leader_signal"] = np.asarray(
        [[True, True], [False, True], [False, False], [False, False]],
        dtype=np.bool_,
    )
    strategy = _strategy(
        "Scoped", "leader_signal", entry_time="next_open",
        setup_skip="Extern(@combined, PositionSum(1) + OrderSum(1)) >= 1",
    )
    portfolio = compile_portfolio(
        [strategy], matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0}
    )
    assert bool(state.active[0, 0])
    assert not bool(state.active[0, 1])


def test_scoped_shares_comparison_uses_referenced_strategy_at_current_symbol():
    matrices = _matrices()
    matrices["follower_signal"][1, :] = True
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower", "follower_signal and Extern(@Leader, Shares == 0)"
    )
    portfolio = compile_portfolio(
        [leader, follower], matrices,
        options={"use_prev_bar_for_entries": False, "allow_multi_strategy_same_symbol": True},
        initial_capital=100_000.0,
    )
    state = run_simulation(portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0})
    assert not bool(state.active[1, 0])
    assert bool(state.active[1, 1])


def test_runtime_extern_can_drive_entry_setup():
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "Extern(@Leader, PositionSum(1)) > 0",
        symbols=["SYM1"],
    )
    portfolio = compile_portfolio(
        [leader, follower],
        _matrices(),
        options={"use_prev_bar_for_entries": False, "allow_multi_strategy_same_symbol": True},
        initial_capital=100_000.0,
        symbols=["SYM0", "SYM1"],
    )
    state = run_simulation(portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0})
    assert bool(state.active[1, 1])


def test_runtime_extern_uses_referenced_equity_and_mark_to_market_state():
    matrices = _matrices()
    matrices["O"][1:, 0] = 110.0
    matrices["H"][1:, 0] = 110.0
    matrices["L"][1:, 0] = 110.0
    matrices["C"][1:, 0] = 110.0
    leader = _strategy(
        "Leader",
        "leader_signal",
        entry_time="this_close",
        exit_time="this_close",
    )
    follower = _strategy(
        "Follower",
        "follower_signal",
        quantity_expr="(Extern(@Leader, Equity) + Extern(@Leader, S.M2M)) / 50020",
        entry_time="this_close",
        exit_time="this_close",
    )
    portfolio = compile_portfolio(
        [leader, follower],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0}
    )

    # SSS-6: the Leader's Equity is its snapshot at the formula bar (50,010 with the bar-1 mark),
    # no longer its equity at the previous close (50,000)
    assert state.shares[1, 1] == pytest.approx(50_020.0 / 50_020.0)


def test_runtime_extern_reuses_current_symbol_static_views(monkeypatch):
    view_calls = 0
    context_prebuilt_flags: list[bool] = []
    original_views = driver_module.build_runtime_symbol_views
    original_context = driver_module.build_runtime_symbol_bar_context

    def _count_views(**kwargs):
        nonlocal view_calls
        view_calls += 1
        return original_views(**kwargs)

    def _record_context(**kwargs):
        context_prebuilt_flags.append(kwargs.get("prebuilt_views") is not None)
        return original_context(**kwargs)

    monkeypatch.setattr(driver_module, "build_runtime_symbol_views", _count_views)
    monkeypatch.setattr(driver_module, "build_runtime_symbol_bar_context", _record_context)

    strategy = _strategy(
        "Scoped",
        "leader_signal",
        setup_skip="Extern(@combined, Equity) < 0",
    )
    portfolio = compile_portfolio(
        [strategy],
        _matrices(),
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio,
        # the loop's own symbol-view reuse is under test, so the compiled core stays off
        options={"fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": "off"},
    )

    assert bool(state.active[0, 0])
    assert view_calls > 0
    assert len(context_prebuilt_flags) > view_calls
    assert all(context_prebuilt_flags)


def test_unknown_runtime_scope_fails_at_compile_time():
    strategy = _strategy(
        "Follower",
        "follower_signal",
        setup_skip="Extern(@Missing, PositionSum(1)) > 0",
    )
    with pytest.raises(ValueError, match="unknown runtime Extern scope"):
        compile_portfolio(
            [strategy],
            _matrices(),
            options={"use_prev_bar_for_entries": False},
            initial_capital=100_000.0,
        )


def test_uniform_true_opposite_allowance_keeps_scope_validation_and_false_fallback():
    matrices = _matrices()
    matrices["AllowOpposite"] = np.ones((4, 2), dtype=bool)
    follower = _strategy(
        "Follower",
        "follower_signal and (Extern(@Leader, Shares == 0) or AllowOpposite)",
    )
    leader = _strategy("Leader", "leader_signal")
    options = {"use_prev_bar_for_entries": False}

    compiled = compile_portfolio(
        [leader, follower], matrices, options=options, initial_capital=100_000.0
    )
    assert compiled.strategies[1].entry_setup_fallback_ast is None
    np.testing.assert_array_equal(compiled.strategies[1].entry_setup_static_gate, matrices["follower_signal"])
    assert not np.any(compiled.strategies[1].entry_signals)
    state = run_simulation(compiled, options=options)
    assert bool(state.active[1, 1])
    assert not np.any(compiled.entry_signals_packed[1])
    repeated = run_simulation(compiled, options=options)
    np.testing.assert_array_equal(repeated.active, state.active)
    assert not np.any(compiled.entry_signals_packed[1])

    scored_follower = _strategy(
        "Follower",
        "follower_signal and (Extern(@Leader, Shares == 0) or AllowOpposite)",
        setup_score="Extern(@combined, PositionSum(1))",
    )
    scored = compile_portfolio(
        [leader, scored_follower], matrices, options=options, initial_capital=100_000.0
    )
    assert scored.strategies[1].setup_score_fallback_ast is not None
    assert bool(run_simulation(scored, options=options).active[1, 1])

    matrices["AllowOpposite"][:] = False
    compiled = compile_portfolio(
        [leader, follower], matrices, options=options, initial_capital=100_000.0
    )
    assert compiled.strategies[1].entry_setup_fallback_ast is not None

    matrices["AllowOpposite"][:] = True
    missing = _strategy(
        "Follower", "follower_signal and (Extern(@Missing, Shares == 0) or AllowOpposite)"
    )
    with pytest.raises(ValueError, match="unknown runtime Extern scope"):
        compile_portfolio(
            [leader, missing], matrices, options=options, initial_capital=100_000.0
        )


def test_false_opposite_allowance_still_reads_held_scope_position():
    matrices = _matrices()
    matrices["leader_signal"][:] = False
    matrices["leader_signal"][0, 1] = True
    matrices["AllowOpposite"] = np.zeros((4, 2), dtype=bool)
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal and (Extern(@Leader, Shares == 0) or AllowOpposite)",
    )
    options = {
        "use_prev_bar_for_entries": False,
        "allow_multi_strategy_same_symbol": True,
    }
    portfolio = compile_portfolio(
        [leader, follower], matrices, options=options, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, options=options)
    assert bool(state.active[0, 1])
    assert not bool(state.active[1, 1])


def test_uniform_true_scope_or_keeps_symbol_dependent_offset_in_scalar_fallback():
    matrices = _matrices()
    prices = np.array([[1.0, 1.0], [10.0, 10.0], [9.0, 9.0], [9.0, 9.0]])
    for field in ("O", "H", "L", "C"):
        matrices[field] = prices.copy()
    matrices["leader_signal"][:] = False
    matrices["Lookback"] = np.tile(np.array([1.0, 2.0]), (4, 1))
    matrices["Always"] = np.ones((4, 2), dtype=bool)
    leader = _strategy("Leader", "leader_signal")
    # The offsets below assume the formula reads the setup bar t - 1.
    follower = _strategy(
        "Follower",
        "C[Lookback] > 5 and (Extern(@Leader, Shares == 0) or Always)",
        entry_time="next_open",
    )
    options = {"use_prev_bar_for_entries": False}
    portfolio = compile_portfolio(
        [leader, follower], matrices, options=options, initial_capital=100_000.0
    )
    assert portfolio.strategies[1].entry_setup_fallback_ast is not None
    state = run_simulation(portfolio, options=options)
    assert bool(state.active[1, 0])
    assert not bool(state.active[1, 1])


def test_runtime_warnings_keep_symbol_names_after_fallback_entry_rows() -> None:
    matrices = _matrices()
    matrices["AllowOpposite"] = np.zeros((4, 2), dtype=bool)
    matrices["follower_signal"][:] = True
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal and (Extern(@Leader, Shares == 0) or AllowOpposite)",
        quantity_expr="pow(equity - equity - 1, 0.5)",  # NaN; x/0 is 0 (divide_values)
    )
    warnings: list[dict] = []
    options = {"use_prev_bar_for_entries": False, "_warning_sink": warnings.append}
    portfolio = compile_portfolio(
        [leader, follower],
        matrices,
        options=options,
        initial_capital=100_000.0,
    )
    portfolio.symbols = ["AAA", "BBB"]
    assert portfolio.strategies[1].entry_setup_fallback_ast is not None
    run_simulation(portfolio, options=options)
    symbols = {w["symbol"] for w in warnings if w.get("strategy") == "Follower"}
    assert symbols == {"BBB"}


@pytest.mark.parametrize(
    "scope,stats_groups",
    [("@combined", None), ("@Leaders", {"Leaders": {"members": ["Leader", "Follower"]}})],
)
def test_bars_per_period_over_a_multi_member_scope_fails_at_compile_time(scope, stats_groups):
    # RES-7: StrategyBarsPer* has no single value over @combined or a StatsGroup (the
    # members can run on different clocks); it used to read the evaluating strategy's own.
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal",
        setup_skip=f"Extern({scope}, StrategyBarsPerYear) > 100",
    )
    options = {"use_prev_bar_for_entries": False}
    if stats_groups is not None:
        options["stats_groups"] = stats_groups
    with pytest.raises(ValueError, match="has no single value"):
        compile_portfolio([leader, follower], _matrices(), options=options, initial_capital=100_000.0)


def test_bars_per_period_over_one_strategy_reads_that_strategy():
    # RES-7: Extern(@Leader, StrategyBarsPerYear) reads the Leader's bars per year,
    # not the evaluating strategy's.
    leader = _strategy("Leader", "leader_signal")
    follower = _strategy(
        "Follower",
        "follower_signal",
        setup_skip="Extern(@Leader, StrategyBarsPerYear) < 100",
    )
    portfolio = compile_portfolio(
        [leader, follower], _matrices(), options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    portfolio.strategies[0].bars_per_year = 12.0  # as a monthly decision clock sets it
    state = run_simulation(portfolio, options={"fee_bps": 0.0, "slippage_bps": 0.0})
    assert bool(state.active[0, 0])
    assert not bool(state.active[1, 1])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_combined_ordersum_mod_counts_working_orders(bar_core):
    matrices = _matrices()
    matrices["sig"] = np.asarray([[True, False], [False, True], [False, False], [False, False]])
    strategy = _strategy(
        "Limit", "sig", entry_limit="90",
        setup_skip="Combined(OrderSum(1)) MOD 2 == 1 or -7 MOD 3 != -1",
    )
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "fee_bps": 0.0, "slippage_bps": 0.0, "entry_order_days": 5, "bar_core": bar_core})
    if bar_core == "auto":
        assert state.core_path == "core"
    assert bool(state.pend_entry[0, 0])
    assert not bool(state.pend_entry[0, 1])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_python_selector_setup_skip_ordersum_counts_working_orders(bar_core):
    # SEL-2: under the Python selectors OrderSum inside an AST SetupSkip read no orders
    # (always 0), so "skip while a working order rests" never skipped. It now counts the
    # strategy's working orders, as RealTest's allocation does.
    matrices = _matrices()
    matrices["sig"] = np.asarray([[True, False], [False, True], [False, False], [False, False]])
    strategy = _strategy("Limit", "sig", setup_skip="OrderSum(1) >= 1", entry_limit="90")
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, selector_mode="sequential", options={
        "fee_bps": 0.0, "slippage_bps": 0.0, "entry_order_days": 5, "bar_core": bar_core})
    assert bool(state.pend_entry[0, 0])
    assert not bool(state.pend_entry[0, 1])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_ast_setup_skip_reads_order_net_exposure(bar_core):
    # SSG-5: an AST-family SetupSkip (here forced by Combined) read OrderNetExp as 0.0
    # while the FlatExpr form reads the exposure RealTest's allocation has scheduled so
    # far; "skip once an order is scheduled" let both same-bar entries through.
    matrices = _matrices()
    matrices["both"] = np.asarray([[True, True], [False, False], [False, False], [False, False]])
    strategy = _strategy(
        "Both", "both",
        setup_skip="(Combined(PositionSum(1)) < 0) | (abs(OrderNetExp) > 0.000001)",
    )
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, selector_mode="realtest", options={
        "fee_bps": 0.0, "slippage_bps": 0.0, "bar_core": bar_core})
    assert int(np.count_nonzero(state.active[0])) == 1


@pytest.mark.parametrize("selector_mode", ["realtest", "sequential"])
def test_runtime_entry_setup_ordersum_counts_working_orders(selector_mode):
    # RES-5: OrderSum in a runtime entry setup read no orders (always 0, so "only while no
    # order rests" never gated). It now counts the scope's working orders at the setup
    # pass, as SEL-2's SetupSkip does: on bar 1 the follower sees the leader's resting
    # limit order from bar 0 and places none (without the leader order it places one).
    def run(leader_signal):
        matrices = _matrices()
        matrices["leader_signal"] = np.asarray(leader_signal)
        leader = _strategy("Leader", "leader_signal", entry_limit="90")
        follower = _strategy("Follower", "follower_signal and Extern(@Leader, OrderSum(1)) == 0",
                             entry_limit="90")
        portfolio = compile_portfolio(
            [leader, follower], matrices,
            options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0,
        )
        return run_simulation(portfolio, selector_mode=selector_mode, options={
            "fee_bps": 0.0, "slippage_bps": 0.0, "entry_order_days": 5})

    gated = run([[True, False], [False, False], [False, False], [False, False]])
    assert bool(gated.pend_entry[0, 0])
    assert not bool(gated.pend_entry[1, 1])
    ungated = run([[False, False]] * 4)
    assert bool(ungated.pend_entry[1, 1])


@pytest.mark.parametrize("selector_mode", ["realtest", "sequential"])
def test_runtime_quantity_ordersum_counts_working_orders(selector_mode):
    # RES-5: an AST Quantity's OrderSum counted no orders. Bar 1's order is sized with bar
    # 0's resting order counted: 1 + 1 shares.
    matrices = _matrices()
    matrices["sig"] = np.asarray([[True, False], [False, True], [False, False], [False, False]])
    strategy = _strategy("Limit", "sig", entry_limit="90", quantity_expr="1 + OrderSum(1)")
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, selector_mode=selector_mode, options={
        "fee_bps": 0.0, "slippage_bps": 0.0, "entry_order_days": 5})
    assert abs(float(state.pend_entry_shares[0, 0])) == 1.0
    assert abs(float(state.pend_entry_shares[0, 1])) == 2.0


def test_runtime_max_setups_ordersum_counts_working_orders():
    # MaxSetups' OrderSum read no orders (always 0; found with RES-5). It counts the working
    # orders as RES-5's passes do: bar 0's resting order makes MaxSetups 0 on bar 1, so the
    # bar-1 setup places no order (the Python selectors do not cap order creation by
    # MaxSetups, so the RealTest allocator shows it).
    selector_mode = "realtest"
    matrices = _matrices()
    matrices["sig"] = np.asarray([[True, False], [False, True], [False, False], [False, False]])
    strategy = _strategy("Limit", "sig", entry_limit="90",
                         max_setups="if(OrderSum(1) >= 1, 0, 2)")
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=100_000.0
    )
    state = run_simulation(portfolio, selector_mode=selector_mode, options={
        "fee_bps": 0.0, "slippage_bps": 0.0, "entry_order_days": 5})
    assert bool(state.pend_entry[0, 0])
    assert not bool(state.pend_entry[0, 1])
