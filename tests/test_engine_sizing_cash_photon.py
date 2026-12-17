import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def _mats_from_ohlcv(  # noqa: PLR0913
    *,
    O: np.ndarray,
    H: np.ndarray | None = None,
    L: np.ndarray | None = None,
    C: np.ndarray | None = None,
    V: np.ndarray | None = None,
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    o = np.asarray(O, dtype=np.float64)
    if o.ndim != 2:
        raise ValueError("O must be (D,N)")
    d, n = o.shape
    h = np.asarray(H if H is not None else o, dtype=np.float64)
    l = np.asarray(L if L is not None else o, dtype=np.float64)
    c = np.asarray(C if C is not None else o, dtype=np.float64)
    v = np.asarray(V if V is not None else np.ones((d, n)), dtype=np.float64)
    if h.shape != (d, n) or l.shape != (d, n) or c.shape != (d, n) or v.shape != (d, n):
        raise ValueError("OHLCV shape mismatch")
    mats: dict[str, np.ndarray] = {"O": o, "H": h, "L": l, "C": c, "V": v, "is_in_universe": np.ones((d, n), dtype=bool)}
    if extra:
        mats.update({str(k): np.asarray(vv) for k, vv in extra.items()})
    return mats


def test_shared_cash_false_uses_per_strategy_cash_buckets() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[60.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "shared_cash": False}
    p = compile_portfolio([s0, s1], mats, opts, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.cash_strat is not None
    assert bool(st.active[0, 0]) is True
    assert bool(st.active[1, 0]) is False
    # CASH-9 (owner 2026-10-02, RealTest job 640c6730): the long clip is the account's cash,
    # so s0 buys its share beyond its own 50 bucket, which goes negative
    assert st.shares[0, 0] == pytest.approx(1.0)
    assert float(st.cash_strat[0]) == pytest.approx(-10.0)
    assert float(st.cash_strat[1]) == pytest.approx(50.0)
    assert float(st.cash[0]) == pytest.approx(40.0)


def test_min_free_cash_entry_gate_uses_per_strategy_cash_in_non_shared_mode() -> None:
    # P3.2/P3.7: the min_free_cash entry gate must check the strategy's OWN cash bucket in
    # non-shared mode (commit deducts cash_strat[si]), NOT the larger portfolio cash[0].
    # init=100, 2 strategies, non-shared -> each cash_strat starts at 50, cash[0]=100.
    # s0 wants to spend 40 (1 share @ 40); min_free_cash=20.
    #   per-strategy (correct): 50 - 40 = 10 < 20 -> BLOCK
    #   portfolio cash[0] (bug): 100 - 40 = 60 >= 20 -> would wrongly ALLOW
    mats = _mats_from_ohlcv(O=np.asarray([[40.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1",
                          exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="O > 0", setup_score="O*0+1",
                          exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "shared_cash": False,
            "min_free_cash": 20.0}
    p = compile_portfolio([s0, s1], mats, opts, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.cash_strat is not None
    # s0's own bucket (50) cannot afford the 40 spend while keeping 20 free -> blocked.
    assert bool(st.active[0, 0]) is False
    assert float(st.cash_strat[0]) == pytest.approx(50.0)
    assert float(st.cash[0]) == pytest.approx(100.0)


def test_percent_sizing_uses_per_strategy_equity_after_this_close_exit() -> None:
    extra = {
        "sig0": np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64),
        "sig1": np.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        "exit0": np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
    }
    mats = _mats_from_ohlcv(
        O=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        H=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        L=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        C=np.asarray([[50.0, 100.0], [100.0, 100.0]]),
        extra=extra,
    )
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="sig0 > 0", setup_score="O*0+1", exit_rule="exit0 > 0", max_positions=1, qty_type="percent", quantity=1.0)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="sig1 > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="percent", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "shared_cash": False, "use_combined_equity": False, "exit_time": "this_close"}
    p = compile_portfolio([s0, s1], mats, opts, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.cash_strat is not None
    assert float(st.cash_strat[0]) == pytest.approx(0.0)
    assert float(st.cash_strat[1]) == pytest.approx(0.0)
    assert bool(st.active[0, 0]) is True
    assert bool(st.active[1, 1]) is True
    assert st.shares[0, 0] == pytest.approx(0.25)  # bar 0 close exit realizes the 50% loss before bar 1 sizing
    assert st.shares[1, 1] == pytest.approx(0.5)


def test_percent_sizing_uses_previous_close_strategy_equity_after_next_open_exit() -> None:
    """The next-open exit restores the sleeve's cash before the same-bar re-entry, which
    sizes from the sleeve at the previous close (RealTest S.Alloc: 0.5 sh marked at 50 =
    25, so 0.25 sh), not from the 50 the exit realized at the open."""
    extra = {
        "sig0": np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64),
        "sig1": np.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        "exit0": np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
    }
    mats = _mats_from_ohlcv(
        O=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        H=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        L=np.asarray([[100.0, 100.0], [100.0, 100.0]]),
        C=np.asarray([[50.0, 100.0], [100.0, 100.0]]),
        extra=extra,
    )
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="sig0 > 0", setup_score="O*0+1", exit_rule="exit0 > 0", max_positions=1, qty_type="percent", quantity=1.0)
    s1 = AdvancedStrategy(name="s1", side="long", entry_setup="sig1 > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="percent", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "shared_cash": False, "use_combined_equity": False, "exit_time": "next_open"}
    p = compile_portfolio([s0, s1], mats, opts, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.cash_strat is not None
    assert float(st.cash_strat[0]) == pytest.approx(25.0)
    assert float(st.cash_strat[1]) == pytest.approx(0.0)
    assert bool(st.active[0, 0]) is True
    assert bool(st.active[1, 1]) is True
    assert st.shares[0, 0] == pytest.approx(0.25)
    assert st.shares[1, 1] == pytest.approx(0.5)


def test_qty_round_step_rounds_down() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.27)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "qty_round_step": 0.1, "shared_cash": True}
    p = compile_portfolio([s0], mats, opts, initial_capital=100.0)
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.shares[0, 0] == pytest.approx(1.2)


def test_quantity_expr_runtime_compiles_to_ast_and_is_used_at_runtime() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[1.0]]))
    s0 = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="O > 0",
        setup_score="O*0+1",
        exit_rule=None,
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
        quantity_expr="equity * 0 + 2",
    )
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0, "shared_cash": True}
    p = compile_portfolio([s0], mats, opts, initial_capital=100.0)
    assert p.strategies[0].quantity_matrix is None
    assert p.strategies[0].quantity_ast is not None
    st = run_simulation(p, selector_mode="sequential", options=opts)
    assert st.shares[0, 0] == pytest.approx(2.0)


def test_run_simulation_records_warning_for_invalid_qty_round_step_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    st = run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "start_idx": 0,
            "qty_round_step": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert st.shares[0, 0] == pytest.approx(1.0)
    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "qty_round_step_option"
        and warning["expression"] == "qty_round_step"
        and warning["fallback_action"] == "fallback_to_zero_qty_round_step"
        for warning in warnings
    )


def test_run_simulation_strict_exceptions_raises_on_invalid_slippage_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)

    with pytest.raises(RuntimeError, match="runtime/cost_option"):
        run_simulation(
            p,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "start_idx": 0,
                "slippage_bps": "bad",
                "strict_exceptions": True,
            },
        )


def test_run_simulation_records_warning_for_invalid_entry_order_calendar_days_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "entry_order_calendar_days": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "entry_order_calendar_days_option"
        and warning["expression"] == "entry_order_calendar_days"
        and warning["fallback_action"] == "disable_calendar_order_expiry"
        for warning in warnings
    )


def test_run_simulation_records_warning_for_invalid_entry_order_days_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "entry_order_days": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "entry_order_days_option"
        and warning["expression"] == "entry_order_days"
        and warning["fallback_action"] == "fallback_to_default_entry_order_days"
        for warning in warnings
    )


def test_run_simulation_records_warning_for_invalid_stop_slip_bps_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "stop_slip_bps": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "fill_type_slippage_option"
        and warning["expression"] == "stop_slip_bps"
        and warning["fallback_action"] == "fallback_to_zero_fill_type_slip_bps"
        for warning in warnings
    )


def test_run_simulation_records_warning_for_invalid_qty_lot_size_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "qty_lot_size": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "quantity_constraint_option"
        and warning["expression"] == "qty_lot_size"
        and warning["fallback_action"] == "fallback_to_zero_quantity_constraint"
        for warning in warnings
    )


def test_run_simulation_strict_exceptions_raises_on_invalid_start_idx_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    p.start_idx = "bad"

    with pytest.raises(RuntimeError, match="runtime/start_idx_option"):
        run_simulation(
            p,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "strict_exceptions": True,
            },
        )


def test_run_simulation_strict_exceptions_raises_on_invalid_entry_order_days_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)

    with pytest.raises(RuntimeError, match="runtime/entry_order_days_option"):
        run_simulation(
            p,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "entry_order_days": "bad",
                "strict_exceptions": True,
            },
        )


def test_run_simulation_strict_exceptions_raises_on_invalid_commission_fixed_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0], [10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)

    with pytest.raises(RuntimeError, match="runtime/commission_option"):
        run_simulation(
            p,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "commission_fixed": "bad",
                "strict_exceptions": True,
            },
        )


def test_run_simulation_records_warning_for_invalid_max_invested_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    st = run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "max_invested": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert st.shares[0, 0] == pytest.approx(1.0)
    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "allocator_cap_option"
        and warning["expression"] == "max_invested"
        and warning["fallback_action"] == "fallback_to_default_allocator_cap"
        for warning in warnings
    )


def test_run_simulation_records_warning_for_invalid_max_same_cat_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)
    warnings: list[dict[str, object]] = []

    run_simulation(
        p,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "max_same_cat": "bad",
            "_warning_sink": warnings.append,
        },
    )

    assert any(
        warning["stage"] == "runtime"
        and warning["handler"] == "allocator_limit_option"
        and warning["expression"] == "max_same_cat"
        and warning["fallback_action"] == "fallback_to_default_allocator_limit"
        for warning in warnings
    )


def test_run_simulation_preserves_zero_max_invested_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "max_invested": 0.0}
    p = compile_portfolio([s0], mats, opts, initial_capital=100.0)

    st = run_simulation(p, selector_mode="sequential", options=opts)

    assert bool(st.active[0, 0]) is False
    assert st.shares[0, 0] == pytest.approx(0.0)


def test_run_simulation_strict_exceptions_raises_on_invalid_max_new_entries_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    p = compile_portfolio([s0], mats, {"use_prev_bar_for_entries": False}, initial_capital=100.0)

    with pytest.raises(RuntimeError, match="runtime/allocator_limit_option"):
        run_simulation(
            p,
            selector_mode="sequential",
            options={
                "use_prev_bar_for_entries": False,
                "max_new_entries": "bad",
                "strict_exceptions": True,
            },
        )


def test_run_simulation_realtest_preserves_zero_max_new_entries_option() -> None:
    mats = _mats_from_ohlcv(O=np.asarray([[10.0]]))
    s0 = AdvancedStrategy(name="s0", side="long", entry_setup="O > 0", setup_score="O*0+1", exit_rule=None, max_positions=1, qty_type="shares", quantity=1.0)
    opts = {"use_prev_bar_for_entries": False, "max_new_entries": 0}
    p = compile_portfolio([s0], mats, opts, initial_capital=100.0)

    st = run_simulation(p, selector_mode="realtest", options=opts)

    assert bool(st.active[0, 0]) is False
    assert st.shares[0, 0] == pytest.approx(0.0)


def test_run_simulation_rejects_retired_rt_cap_long_option() -> None:
    with pytest.raises(ValueError, match="cap_long"):
        validate_photon_options({"cap_long": "bad"}, strict=True)


def test_run_simulation_rejects_retired_rt_cap_long_even_in_strict_mode() -> None:
    with pytest.raises(ValueError, match="cap_long"):
        validate_photon_options(
            {"cap_long": "bad", "strict_exceptions": True}, strict=True
        )
