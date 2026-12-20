"""Concrete P5 review counterexamples, compared with the unchanged Python engine."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401
from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.engine.rust.spec import run

pytest.importorskip("photon_rust_core")


def _frame(prices, *, dates=None, symbol="ES", timeframe="1d"):
    dates = pd.bdate_range("2025-01-06", periods=len(prices)) if dates is None else dates
    frame = pd.DataFrame({**{key: prices for key in "OHLC"}, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    return frame


def _strategy(**fields):
    return AdvancedStrategy(**dict(name="review", side="long", entry_setup="BarNum == 1",
        entry_time="this_close", exit_rule="BarsHeld >= 1", exit_time="this_close",
        qty_type="shares", quantity=1, max_positions=1) | fields)


def _options(**options):
    return dict(selector_mode="realtest", allocator_mode="realtest", use_prev_bar_for_entries=False,
                liquidate_on_end=True, bar_core="off") | options


def _strict(strategy, frame, options, capital=10_000, python=None):
    # python: [PY]'s own copy of the strategy (python_close_rule_plus_one)
    reference = run_backtest(python or strategy, frame, capital, {**options, "core": "python"})
    candidate = run_backtest(strategy, frame, capital, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows)
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    return reference, candidate


def _fallback(strategy, frame, options, reason):
    with pytest.raises(RustUnsupported, match=reason):
        run(strategy, frame, 10_000, options)
    candidate = run_backtest(strategy, frame, 10_000, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(reason in row["core_fallback"]["reason"] for row in rows)
    reference = run_backtest(strategy, frame, 10_000, {**options, "core": "python"})
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference


def test_daily_only_symbol_preserves_imported_economics():
    dates = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:00Z"
                              for day in (6, 7, 8) for hour in range(8, 16)])
    fine = _frame([100.] * len(dates), dates=dates, symbol="FINE", timeframe="1h")
    daily = _frame([100., 102., 104.], dates=pd.date_range("2025-01-06", periods=3, tz="UTC"))
    daily.attrs["session"] = "day"
    strategy = _strategy(session="day", decision_timeframe="1d", symbols=["ES"])
    options = _options(timeframe="1h", sessions={"day": "08:00 - 16:00"}, tf_data={"1d": daily},
        time_index_guard="off", realtest_data_bindings={"economics": True},
        instrument_metadata_by_symbol={"FINE": {"point_value": 1},
            "ES": {"point_value": 50, "margin": 1000, "tick_size": .25, "asset_class": "futures"}})
    # KNOWN_BUGS Daily-Intraday-1 case 3 (Rust-only): the ThisClose `BarsHeld >= 1` read on 1/7's last row counts
    # the closes held before it, none for the 1/6 close entry, so ES closes at 1/8's 104, not at 1/7's 102 ([PY] runs
    # it as `BarsHeld >= 2` for the strict compare): 1 contract x (104 - 100) x point value 50.
    plain = run_backtest(strategy, fine, 10_000, {**options, "core": "python"})
    assert plain["trades"][0]["pnl"] == 100  # [PY] as written: 1/7's close
    _, candidate = _strict(strategy, fine, options, python=python_close_rule_plus_one([strategy]))
    assert candidate["trades"][0]["pnl"] == 200
    assert candidate["trades"][0]["point_value"] == 50


def test_all_futures_cash_floors_are_enforced():
    strategy = _strategy(quantity=2, futures_margin="1000")
    reference, _ = _strict(strategy, _frame([100.] * 4), _options(stats_groups={
        "a_loose": {"members": ["review"], "min_free_cash": 0},
        "z_strict": {"members": ["review"], "min_free_cash": 9000}}))
    assert not reference["trades"]


def test_named_timeframe_extern_refuses_scoped_producer():
    dates = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:00Z"
                              for day in (6, 7) for hour in range(8, 16)])
    frame = _frame([100., 100.] + [200.] * 6 + [100.] * 8, dates=dates, timeframe="1h")
    strategy = _strategy(session="morning", decision_timeframe="1d", entry_setup="Extern(~Daily,C)>150",
                         exit_rule="False")
    reference = _fallback(strategy, frame, _options(timeframe="1h", sessions={"morning": "08:00 - 10:00"},
        time_index_guard="off"), "timeframe Extern from a named Session")
    assert len(reference["trades"]) == 1


def test_financing_charges_only_test_clock_decisions():
    dates = pd.date_range("2025-01-06 08:00Z", periods=8, freq="30min")
    frame = _frame([100.] * 8, dates=dates, timeframe="30m")
    strategy = _strategy(session="day", decision_timeframe="1h", exit_rule="False")
    options = _options(timeframe="1h", sessions={"day": "08:00 - 12:00"}, time_index_guard="off",
                       accrue_financing_interest=True, long_financing_rate_annual=.252,
                       financing_periods_per_year=252)
    reference, candidate = _strict(strategy, frame, options)
    assert reference["interest_cash_flow"] == pytest.approx(-.4)
    assert candidate["interest_cash_flow"] == pytest.approx(-.4)


def test_position_dependent_pyramid_margin_runs_on_rust():
    # Row 47 (R4.6): the add's FuturesMargin reads Shares as the pre-add holding (110 a contract), blended with the
    # entry's 100 to 105: 210 of collateral, which the exit reads
    strategy = _strategy(entry_setup="BarNum <= 2", entry_time="next_open", allow_pyramid=True,
                         max_pyramid=1, futures_margin="100 + 10*Shares", exit_rule="S.FuturesMargin > 205")
    reference, _ = _strict(strategy, _frame([100., 101., 102., 103., 104.]), _options())
    assert reference["trades"][0]["shares"] == 2


@pytest.mark.parametrize("commission", [-5., float("nan"), float("inf"), True])
def test_invalid_scalar_commission_falls_back(commission):
    reference = _fallback(_strategy(commission_fixed=commission), _frame([100.] * 3),
                          _options(fee_model="commission", commission_fixed=2),
                          "commission_fixed must be a finite nonnegative number")
    assert reference["trades"][0]["pnl"] == -4


def test_metadata_tick_alone_does_not_round_fills():
    reference, _ = _strict(_strategy(), _frame([100.125] * 3), _options(
        realtest_data_bindings={"economics": True}, instrument_metadata_by_symbol={
            "ES": {"point_value": 50, "tick_size": .25, "asset_class": "futures"}}))
    assert reference["trades"][0]["entry_price"] == 100.125


def test_fixed_commission_uses_decimal_half_cent_rounding():
    reference, _ = _strict(_strategy(commission_fixed=1.005), _frame([100.] * 3),
                          _options(fee_model="commission", realtest_cost_semantics=True))
    assert reference["trades"][0]["entry_commission"] == 1.01
    assert reference["trades"][0]["exit_commission"] == 1.01


def test_trade_value_fields_are_bound_outside_fill_and_serialization_loops():
    # No output mismatch exists for this performance defect. Guard the reported
    # unconditional string lookups, alongside the ordinary-book strict control below.
    root = Path(__file__).resolve().parents[1] / "rust_core/src"
    engine = (root / "engine.rs").read_text()
    close = engine.split("fn close(", 1)[1].split("fn ", 1)[0]
    entry = engine.split('let entry_trade_value=', 1)[1].split("pos.open", 1)[0]
    assert '"exit_trade_value"' not in close
    assert '"entry_trade_value"' not in entry
    serialization = (root / "lib.rs").read_text().split("for tr in &out.trades", 1)[1].split('d.set_item("trades"', 1)[0]
    assert "spec.strategies.iter().any" not in serialization


def test_ordinary_book_without_trade_values_remains_strict():
    _strict(_strategy(entry_setup="True"), _frame([100., 102., 104., 106., 108.]), _options())


def test_reference_capture_refuses_offsetting_tracker_components():
    frame = _frame([100.] * 3)
    frame["funding_rate"] = -.001
    # Funding credits and financing debits cancel exactly. The diagnostic
    # tracker accumulator cannot establish either separate component.
    with pytest.raises(AssertionError, match="separately recorded carry components"):
        run_backtest(_strategy(is_tracker=True, exit_rule="False"), frame, 10_000,
            _options(accrue_funding=True, accrue_financing_interest=True,
                     long_financing_rate_annual=.252, financing_periods_per_year=252))


@pytest.mark.parametrize("entry_time", ["next_open", "next_close", "this_close", "intraday"])
def test_entry_commission_uses_completed_setup_bar(entry_time):
    fields = {"entry_limit": "C*3"} if entry_time == "intraday" else {}
    strategy = _strategy(entry_time=entry_time, commission="C/100", **fields)
    reference, _ = _strict(strategy, _frame([100., 200., 150., 300.]),
                           _options(fee_model="commission"))
    assert reference["trades"][0]["entry_commission"] == 1.


def test_pyramid_entry_commission_uses_completed_setup_bar():
    strategy = _strategy(entry_time="next_open", entry_setup="BarNum<=2", commission="C/100",
        allow_pyramid=True, max_pyramid=1, exit_rule="BarsHeld>=3")
    _strict(strategy, _frame([100., 200., 150., 300., 250.]), _options(fee_model="commission"))


def test_cash_floor_reduce_checks_dollar_floor_before_quantity_round():
    strategy = _strategy(quantity=2, futures_margin="1", reduce=True)
    reference, _ = _strict(strategy, _frame([100.] * 4), _options(stats_groups={
        "floor": {"members": ["review"], "min_free_cash": 9999.5}}))
    assert not reference["trades"]


def test_carried_entry_commission_uses_completed_setup_bar():
    strategy = _strategy(entry_time="next_open", allow_missing_bar=True, commission="C/100")
    reference, _ = _strict(strategy, _frame([100., np.nan, 200., 200.]),
                           _options(timeframe="1d", fee_model="commission"))
    assert reference["trades"][0]["entry_commission"] == 1.


def test_carried_day_order_commission_resolves_source_at_actual_fill():
    dates = pd.date_range("2025-01-06 09:30", periods=4, freq="h")
    frame = _frame([100., 200., 300., 300.], dates=dates, timeframe="1h")
    frame["L"] = [90., 100., 40., 290.]
    # A one-bar order placed again on the next bar (the old unscheduled Day lifetime; an unscheduled intraday Day
    # order now rests for its session, wave F2).
    strategy = _strategy(entry_time="intraday", entry_setup="BarNum<=2", entry_limit="50", commission="C/100")
    reference, _ = _strict(strategy, frame, _options(timeframe="1h", fee_model="commission"))
    assert reference["trades"][0]["entry_commission"] == 2.


@pytest.mark.parametrize("mode", ["daily", "managed_base"])
@pytest.mark.parametrize("available,library_available", [(False, False), (True, True),
                                                       (False, True), (True, False)])
def test_available_helper_warmup_uses_the_producer_policy(mode, available, library_available):
    prices = np.repeat([100., 110., 100., 100.], 24 if mode == "daily" else 1)
    dates = pd.date_range("2024-01-01", periods=len(prices), freq="h")
    frame = _frame(prices, dates=dates, timeframe="1h")
    setup = "C > lowest_c_3_avail * 1.05 and Extern(@Idle, Shares == 0)"
    strategies = [_strategy(name="D", entry_setup=setup, exit_rule="False",
                           entry_time=None, entry_limit="C",
                           decision_timeframe="1d" if mode == "daily" else None)]
    strategies.append(_strategy(name="Idle", entry_setup="0", exit_rule="False",
                                decision_timeframe="1d" if mode == "managed_base" else None))
    options = _options(
        timeframe="1h", bars_per_session=24 if mode == "daily" else 4,
        use_prev_bar_for_entries=True, rt_source_lifecycle=True,
        use_available_bars=available, rt_use_available_bars=available,
        rt_library_use_available_bars=library_available)
    reference, _ = _strict(strategies, frame, options)  # strict windows: the Rust start row has run.py's warm-up
    rows = reference if isinstance(reference, list) else [reference]
    # On the Daily clock the window reads the bars the symbol has, as native RealTest. On the base clock the run's
    # warm-up still skips these rows without available bars (a separate open item).
    expected = [48] if mode == "daily" else [2] if available else []
    assert [trade["entry_date"] for trade in rows[0]["trades"]] == expected


def test_zero_allocation_basis_omits_the_trade_fraction():
    frame = pd.concat([
        _frame([100., 100., 1., 1., 1.], symbol="B"),
        _frame([100.] * 5, symbol="G"),
    ]).sort_index()
    strategies = [
        _strategy(name="Bad", symbols=["B"], entry_setup="BarNum == 1 or BarNum == 3",
                  entry_time="next_open", exit_rule="BarNum == 2", exit_time="next_open",
                  quantity_expr="if(BarNum == 1, 10, 1)"),
        _strategy(name="Good", symbols=["G"], entry_time="next_open", exit_rule="False", quantity=10.),
    ]
    reference, _ = _strict(strategies, frame, _options(
        timeframe="1d", use_prev_bar_for_entries=True, allow_negative_free_cash=True), capital=1000.)
    trades = next(row["trades"] for row in reference if row["strategy_name"] == "Bad")
    assert len(trades) == 2
    assert trades[1]["allocation_basis"] == 0.0
    assert "fraction" not in trades[1]
