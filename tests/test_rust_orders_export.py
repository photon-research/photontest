"""Orders mode uses the same completed book and next-bar decisions on both cores."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.orders_mode import emit_next_bar_orders
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.engine.session import StepSession
from photontest.engine.step_inputs import order_key
from tests.engine_corpus import _realtest_options, result_items


def _frame(last="2024-03-28", *, periods=5, symbols=("A", "B")):
    dates = pd.bdate_range(end=last, periods=periods)
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    frame = pd.DataFrame(dict(O=100., H=101., L=99., C=100., V=1000.), index=index)
    frame["enter_held"] = 0.
    frame.loc[(dates[0], slice(None)), "enter_held"] = 1.
    frame["last_real"] = 0.
    frame.loc[(dates[-1], slice(None)), "last_real"] = 1.
    return frame, dates


def _strategy(name="hold", **overrides):
    return AdvancedStrategy(**{
        "name": name, "side": "long", "entry_setup": "enter_held > 0", "entry_time": "next_open",
        "exit_rule": "0", "exit_time": "next_open", "qty_type": "shares", "quantity": 2.,
        "max_positions": 2, **overrides,
    })


def _orders(strategies, frame, *, core, **options):
    orders = emit_next_bar_orders(strategies, frame, 100_000., _realtest_options(core=core, **options))
    for item in result_items(orders.result):
        assert item.get("core_path", "python") == ("rust" if core == "rust_only" else "python")
    return orders


def _compare_export(python, rust):
    assert rust.timestamp == python.timestamp
    assert rust.last_timestamp == python.last_timestamp
    assert rust.timestamp_rule == python.timestamp_rule
    assert rust.undetermined == python.undetermined
    assert rust.basis["completed_cash"] == pytest.approx(python.basis["completed_cash"], abs=0.01, rel=0.)
    for field, sort_by in [("positions", ["owner", "symbol"]), ("targets", ["owner", "symbol"]),
                           ("without_bar", ["strategy", "symbol"]), ("orders", None)]:
        lhs, rhs = getattr(python, field), getattr(rust, field)
        if sort_by:
            lhs, rhs = lhs.sort_values(sort_by), rhs.sort_values(sort_by)
        pd.testing.assert_frame_equal(lhs.reset_index(drop=True), rhs.reset_index(drop=True),
                                      check_dtype=False, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("last,expected", [("2024-03-08", "2024-03-11"), ("2024-03-28", "2024-04-01")])
def test_xnys_synthetic_row_is_flat_and_neutral_and_does_not_extend_missing_symbol(last, expected):
    frame, dates = _frame(last)
    frame = frame.drop(index=(dates[-1], "B"))
    frame["split_ratio"] = 1.
    frame["dividend"] = 0.
    frame.loc[(dates[-1], "A"), ["O", "H", "L", "C", "V", "split_ratio", "dividend"]] = [48, 53, 47, 50, 900, 2, 1]
    strategy = _strategy(exit_rule="last_real > 0")
    python, rust = [_orders([strategy], frame, core=core, calendar="XNYS", corporate_action_policy="separate_actions",
                            rt_source_lifecycle=True) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.timestamp == pd.Timestamp(expected)
    assert rust.positions.set_index("symbol").quantity.to_dict() == pytest.approx({"A": 4., "B": 2.})
    assert list(rust.without_bar.symbol) == ["B"]
    assert list(rust.orders.symbol) == ["A"]
    assert rust.orders.iloc[0].quantity == pytest.approx(4.)
    trade, = result_items(rust.result)[0]["trades"]
    assert trade["exit_kind"] == "market"
    assert trade["dividends"] == pytest.approx(4.)
    assert rust.basis["completed_cash"] == pytest.approx(100_000. - 400. + 4.)


@pytest.mark.parametrize("periods", [6, 7])
def test_synthetic_session_cannot_trigger_a_data_ended_liquidation(periods):
    frame, dates = _frame(periods=periods)
    frame = frame.drop(index=[(date, "B") for date in dates[2:]])
    strategies = [_strategy(symbols=("B",))]
    python, rust = [_orders(strategies, frame, core=core, rt_source_lifecycle=True)
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.orders.empty
    trades = result_items(rust.result)[0]["trades"]
    if periods == 6:
        assert list(rust.without_bar.symbol) == ["B"]
        assert not trades
    else:
        assert rust.without_bar.empty
        trade, = trades
        assert (trade["exit_kind"], trade["exit_date"]) == ("data_ended", len(dates) - 1)


def test_market_open_exit_fill_sized_entry_and_close_events_are_in_phase_order():
    frame, dates = _frame(symbols=("A", "B", "C"))
    frame.loc[(dates[-1], "A"), ["O", "H", "L", "C"]] = [100, 105, 99, 104]
    strategies = [
        _strategy("dip", symbols=("A",), exit_rule="last_real > 0"),
        _strategy("short", side="short", symbols=("B",),
                  exit_rule="last_real > 0", exit_time="next_close"),
        _strategy("new_open", symbols=("A",), entry_setup="last_real > 0", qty_type="money", quantity=1040.,
                  qty_price="fill_price"),
        _strategy("new_close", symbols=("C",), entry_setup="last_real[1] > 0 and V == 1000", entry_time="this_close"),
    ]
    python, rust = [_orders(strategies, frame, core=core) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.orders[["strategy", "action", "boundary"]].itertuples(index=False, name=None)) == [
        ("dip", "exit", "open"), ("new_open", "entry", "open"),
        ("short", "exit", "close"), ("new_close", "entry", "close"),
    ]
    assert rust.orders.quantity.to_list() == pytest.approx([2., 10., 2., 2.])
    assert rust.orders.reference_price.to_list() == pytest.approx([104., 104., 100., 100.])
    assert rust.positions.set_index("owner").quantity.to_dict() == pytest.approx({"dip": 2., "short": -2.})
    assert set(pd.to_datetime(rust.positions.entry_ts)) == {dates[1]}
    assert rust.basis["completed_cash"] == pytest.approx(100_000.)


def test_size_formula_using_the_fill_bar_is_reported_as_undetermined():
    frame, dates = _frame()
    frame.loc[(dates[-1], "A"), ["O", "H", "L", "C"]] = [100, 106, 99, 105]
    strategies = [_strategy(symbols=("A",), entry_setup="last_real > 0", quantity_expr="O / 10")]
    python, rust = [_orders(strategies, frame, core=core, entry_quantity_expr_timing="fill_bar")
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.orders.iloc[0].quantity == pytest.approx(10.5)
    assert not rust.orders.iloc[0].determined


@pytest.mark.parametrize("days", [0, 1, 3])
@pytest.mark.parametrize("entry_time,levels,side,kind,stop,limit", [
    (None, {"entry_limit": "C - 2.1"}, "long", "limit", None, 98.),
    ("next_open", {"entry_stop": "C"}, "short", "stop", 100., None),
    ("intraday", {"entry_stop": "C", "entry_limit": "C + .4"}, "long", "stop_limit", 100., 100.5),
])
def test_price_entry_is_exported_without_filling(days, entry_time, levels, side, kind, stop, limit):
    frame, _ = _frame(symbols=("A",))
    strategies = [_strategy("price", side=side, entry_setup="last_real > 0", entry_time=entry_time,
                            price_round=.5, quantity=4.9, **levels)]
    options = dict(entry_order_days=days, qty_round_step=1.)
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    row, = rust.orders.itertuples(index=False)
    assert (row.action, row.side, row.order_type) == ("entry", side, kind)
    assert row.boundary == ("open" if entry_time == "next_open" else "intraday")
    assert row.quantity == pytest.approx(4.)
    for actual, expected in [(row.stop_price, stop), (row.limit_price, limit)]:
        if expected is None:
            assert pd.isna(actual)
        else:
            assert actual == pytest.approx(expected)
    assert row.determined and not row.attached
    assert row.order_key == order_key("price", "A", rust.timestamp, "entry",
                                      "buy" if side == "long" else "sell", kind)
    assert result_items(rust.result)[-1]["account_summary"]["position_mark_value"] == pytest.approx(0.)


def test_expiring_working_order_is_exported_but_a_missing_bar_cannot_send_it():
    frame, dates = _frame()
    frame["arm"] = 0.
    frame.loc[(dates[-2], "A"), "arm"] = 1.
    frame.loc[(dates[-3], "B"), "arm"] = 1.
    frame = frame.drop(index=(dates[-1], "B"))
    strategies = [_strategy("working", entry_setup="arm > 0", entry_time=None, entry_limit="C - 2",
                            quantity=2.9)]
    options = dict(entry_order_days=3, qty_round_step=1., rt_source_lifecycle=True)
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    row, = rust.orders.itertuples(index=False)
    assert (row.symbol, row.order_type, row.quantity) == ("A", "limit", 2.)
    missing, = rust.without_bar.itertuples(index=False)
    assert (missing.symbol, missing.order_type, missing.quantity) == ("B", "working_entry", 2.)


def test_zero_shares_drop_after_order_price_sizing():
    frame, _ = _frame(symbols=("A",))
    strategies = [_strategy("zero", entry_setup="last_real > 0", entry_time=None, entry_limit="C",
                            qty_final="0.25 * Shares")]
    options = dict(entry_order_days=3, qty_round_step=1., include_refused_entries=True)
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.orders.empty
    for orders in (python, rust):
        refusals = result_items(orders.result)[-1]["refused_entries"]
        assert any(row["cap_name"] == "qty_zero_after_sizing" for row in refusals)


def test_zero_share_day_entry_never_becomes_an_order():
    frame, _ = _frame(symbols=("A",))
    strategies = [_strategy("zero", entry_setup="last_real > 0", entry_time=None, entry_limit="C",
                            qty_final="0.25 * Shares")]
    for core in ("python", "rust_only"):
        orders = _orders(strategies, frame, core=core, qty_round_step=1., entry_order_days=0)
        assert orders.orders.empty


def test_held_protection_survives_a_synthetic_touch_and_reports_the_missing_position():
    frame, dates = _frame()
    frame = frame.drop(index=(dates[-1], "B"))
    # Both synthetic levels equal the synthetic close, but neither can execute.
    strategies = [_strategy("protected", quantity=8., exit_stop="if(last_real, C, C - 5)",
                            exit_limit="if(last_real, C, C + 5)", exit_stop_qty="0.25", exit_limit_qty="0.5")]
    python, rust = [_orders(strategies, frame, core=core, rt_source_lifecycle=True)
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.positions.symbol) == ["A", "B"]
    assert list(rust.without_bar.symbol) == ["B"]
    assert list(rust.orders[["symbol", "action", "order_type", "boundary"]].itertuples(index=False, name=None)) == [
        ("A", "exit", "stop", "intraday"), ("A", "exit", "limit", "intraday"),
    ]
    assert rust.orders.stop_price.iloc[0] == pytest.approx(100.)
    assert rust.orders.limit_price.iloc[1] == pytest.approx(100.)
    assert list(rust.orders.quantity) == pytest.approx([2., 4.])
    assert rust.orders.determined.all() and not rust.orders.attached.any()
    assert not result_items(rust.result)[0]["trades"]


def test_synthetic_stop_cannot_release_capacity_for_a_market_entry():
    frame, _ = _frame()
    strategies = [
        _strategy("protected", symbols=("A",), exit_stop="if(last_real, C, C - 5)"),
        _strategy("close", symbols=("B",), entry_setup="last_real[1] > 0", entry_time="this_close"),
    ]
    options = dict(stats_groups={"all": {"members": ["ALL"], "max_positions": 1}})
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.orders.order_type) == ["stop"]
    assert not result_items(rust.result)[-1]["trades"]


def test_open_market_fill_emits_attached_levels_without_exiting():
    frame, _ = _frame(symbols=("A",))
    strategies = [_strategy("protected", entry_setup="last_real > 0", exit_stop="FillPrice",
                            exit_limit="FillPrice + 5")]
    python, rust = [_orders(strategies, frame, core=core) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.orders["order_type"]) == ["market", "stop", "limit"]
    assert list(rust.orders.attached) == [False, True, True]
    account = result_items(rust.result)[-1]["account_summary"]
    assert account["position_mark_value"] == pytest.approx(200.)


def test_this_close_limit_is_emitted_without_exiting_on_the_synthetic_close():
    frame, _ = _frame(symbols=("A",))
    strategies = [_strategy("close_limit", exit_limit="if(BarNum >= 6, C, C + 5)",
                            exit_limit_time="this_close")]
    python, rust = [_orders(strategies, frame, core=core) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    row, = rust.orders.itertuples(index=False)
    assert (row.action, row.order_type, row.boundary, row.determined) == ("exit", "limit", "close", False)
    assert row.limit_price == pytest.approx(100.)
    assert not result_items(rust.result)[0]["trades"]


def build_target_offset_provider():
    def compute(cache, matrices):
        return {"X_TARGET_OFFSET": np.array(matrices["X_SIGNAL_SPREAD"], dtype=float, copy=True)}

    return {"name": "target_offset", "outputs": ["X_TARGET_OFFSET"], "compute": compute}


def build_cache_only_provider():
    def compute(cache):
        return {"unused": np.zeros((len(cache.all_dates), len(cache.symbols)))}

    return {"name": "cache_only", "outputs": ["unused"], "compute": compute}


def test_unsupported_provider_refusal_identifies_the_provider():
    frame, _ = _frame()
    with pytest.raises(RustFallbackRefused, match="feature provider 'cache_only'.*without the matrices"):
        _orders([_strategy()], frame, core="rust_only",
                feature_providers=[f"{__name__}:build_cache_only_provider"])


def test_fill_time_target_reads_the_frozen_decision_provider_row():
    frame, dates = _frame()
    frame["X_SIGNAL_SPREAD"] = 8.
    frame.loc[(dates[-1], "A"), "X_SIGNAL_SPREAD"] = 12.
    # A real passive entry fills historically; B has a new passive entry for
    # the broker, which will need the frozen offset when its target is attached.
    frame.loc[(dates[1], "A"), "L"] = 97.
    frame.loc[(dates[0], "B"), "enter_held"] = 0.
    frame.loc[(dates[-1], "B"), "enter_held"] = 1.
    strategies = [_strategy("SleeveB", entry_time=None, entry_limit="C - 2",
                            exit_limit="C + 0.25 * X_TARGET_OFFSET")]
    options = dict(feature_providers=[f"{__name__}:build_target_offset_provider"], same_bar_entry_exit=True,
                   entry_order_days=3)
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.feature_values["symbols"] == python.feature_values["symbols"] == ["A", "B"]
    assert set(rust.feature_values["rows"]) == set(python.feature_values["rows"]) == {dates[-1], rust.timestamp}
    for date in rust.feature_values["rows"]:
        values = rust.feature_values["rows"][date]["x_target_offset"]
        assert values == pytest.approx(python.feature_values["rows"][date]["x_target_offset"])
    assert rust.feature_values["rows"][dates[-1]]["x_target_offset"] == pytest.approx([12., 8.])
    assert rust.orders.set_index("symbol").limit_price.to_dict() == pytest.approx({"A": 103., "B": 98.})


@pytest.mark.parametrize("ending_on_last_real_bar", [False, True])
def test_symbol_end_settlement_precedes_the_completed_book_snapshot(ending_on_last_real_bar):
    frame, dates = _frame()
    terminal_row = len(dates) - (1 if ending_on_last_real_bar else 2)
    if not ending_on_last_real_bar:
        frame = frame.drop(index=(dates[-1], "B"))
    metadata = {"B": {"delist_date": dates[terminal_row].date().isoformat()}}
    strategies = [_strategy("protected", exit_stop="C - 5")]
    python, rust = [_orders(strategies, frame, core=core, instrument_metadata_by_symbol=metadata,
                            rt_source_lifecycle=True) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.positions.symbol) == ["A"]
    assert list(rust.orders.symbol) == ["A"]
    assert rust.without_bar.empty
    trade, = result_items(rust.result)[0]["trades"]
    assert (trade["symbol"], trade["exit_kind"], trade["exit_date"]) == ("B", "end_of_data", terminal_row)


def test_orders_retains_its_timestamp_when_every_symbol_has_settled():
    frame, dates = _frame(symbols=("A",))
    metadata = {"A": {"delist_date": dates[-1].date().isoformat()}}
    python, rust = [_orders([_strategy()], frame, core=core, instrument_metadata_by_symbol=metadata)
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert rust.timestamp > dates[-1]
    assert rust.positions.empty and rust.orders.empty and rust.without_bar.empty
    trade, = result_items(rust.result)[0]["trades"]
    assert (trade["exit_kind"], trade["exit_date"]) == ("end_of_data", len(dates) - 1)


@pytest.mark.parametrize("options,reason", [
    (dict(volume_overflow="spill", max_volume_participation=0.01), "volume spill"),
    (dict(exit_volume_participation=0.01), "exit volume participation"),
])
def test_working_remainders_refuse(options, reason):
    frame, _ = _frame()
    with pytest.raises(RustFallbackRefused, match=reason):
        _orders([_strategy(quantity=20.)], frame, core="rust_only", **options)


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_sqrt_impact_orders_export_matches_python(entry_time):
    """Row 49 (j): slippage_model='sqrt_impact' in Orders mode: the completed book's fills paid the impact on their
    size, and the next bar's orders are sized from that book, on both cores."""
    frame, dates = _frame(periods=8)
    frame["V"] = np.linspace(200., 900., len(frame))
    frame["enter_held"] = 0.
    frame.loc[(dates[[0, 3, 6]], slice(None)), "enter_held"] = 1.
    strategy = _strategy(entry_time=entry_time, exit_rule="BarsHeld >= 2", exit_time=entry_time,
                         qty_type="percent", quantity=.3)
    options = dict(slippage_model="sqrt_impact", slippage_model_coef=.2, fee_model="commission")
    python, rust = [_orders([strategy], frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    from photontest.engine.rust.compare import compare_results
    report = compare_results(python.result, rust.result, kind="case", exact=True)
    assert report.passed, report.text()
    trades = [t for row in result_items(rust.result) for t in row.get("trades") or ()]
    assert trades and any(t["entry_price"] != t["raw_entry_price"] for t in trades)


def test_quantity_reading_account_equity_and_strategy_m2m_runs_in_orders_mode():
    """Backtests run these Quantity reads on Rust, and so do Orders runs (live steps): [PY] sizes the order again
    after its fill only for the trade's `reduced` label, which no order or position reads."""
    frame, dates = _frame(periods=6)
    frame["enter_held"] = 0.
    frame.loc[(dates[0], "A"), "enter_held"] = 1.
    frame.loc[(dates[-1], "B"), "enter_held"] = 1.
    frame.loc[(dates[2:], "A"), ["O", "H", "L", "C"]] = [104., 113., 103., 112.]
    strategy = _strategy(qty_type="shares", quantity_expr="AccountEquity / 1000 + S.M2M / 2")
    order, = _orders([strategy], frame, core="python").orders.itertuples(index=False)
    assert order.symbol == "B" and order.quantity > 600.  # 100 A held at 100, marked at 112: S.M2M = 1200
    _compare_export(_orders([strategy], frame, core="python"), _orders([strategy], frame, core="rust_only"))


def test_prepricing_children_of_unfilled_entries_refuses():
    frame, _ = _frame()
    strategy = _strategy("parent", entry_time=None, entry_limit="C - 2", exit_limit="FillPrice + 5")
    with pytest.raises(RustFallbackRefused, match="parent: .*children of unfilled entry"):
        emit_next_bar_orders([strategy], frame, 100_000., _realtest_options(core="rust_only"),
                             price_entry_children=True)


def _fill(owner, symbol, timestamp, action, side, kind, shares, price=None, **extra):
    return {"order_key": order_key(owner, symbol, timestamp, action, side, kind),
            "filled_quantity": shares, "average_fill_price": price, **extra}


@pytest.mark.parametrize("shared_cash", [True, False])
@pytest.mark.parametrize("broker_equity", [120_000., 80_000.])
def test_account_value_scales_real_owners_and_next_bar_sizing(broker_equity, shared_cash):
    frame, dates = _frame(symbols=("A", "B", "C", "D", "T"))
    frame.loc[(dates[-1], ["A", "T"]), ["C", "H"]] = 110.
    frame.loc[(dates[0], ["C", "D"]), "enter_held"] = 0.
    frame.loc[(dates[-1], ["C", "D"]), "enter_held"] = 1.
    strategies = [
        _strategy("first", symbols=("A", "C"), allocation=.3, qty_type="percent", quantity=.1),
        _strategy("second", symbols=("B", "D"), allocation=.7, qty_type="percent", quantity=.1),
        _strategy("tracker", symbols=("T",), is_tracker=True, quantity=20.),
    ]
    options = dict(use_combined_equity=False, shared_cash=shared_cash, include_pnl_attribution=True)
    base = _orders(strategies, frame, core="python", **options)
    python, rust = [_orders(strategies, frame, core=core, **options, account_value={dates[-1]: broker_equity})
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    before, actual = [result_items(run.result) for run in (base, rust)]
    old_equity = before[-1]["equity_curve"][-2]
    assert actual[-1]["equity_curve"][-2] == pytest.approx(broker_equity)
    assert actual[-1]["pnl_attribution"]["external_flows"] == pytest.approx([0.] * 4 + [broker_equity - old_equity, 0.])
    assert rust.basis["completed_cash"] - base.basis["completed_cash"] == pytest.approx(broker_equity - old_equity)
    for index in (0, 1, 2):
        previous = before[index]["equity_curve_alloc"][-2]
        assert actual[index]["equity_curve_alloc"][-2] == pytest.approx(
            previous if index == 2 else previous * broker_equity / old_equity)
    assert list(rust.orders.symbol) == ["C", "D"]
    assert rust.orders.quantity.to_numpy() == pytest.approx(base.orders.quantity * broker_equity / old_equity)


@pytest.mark.parametrize("reported,expected", [(0., 0.), (1e-11, 0.), (3.5, 3.5), (20., 10.)])
@pytest.mark.parametrize("kind", ["market", "limit", "stop"])
def test_covered_entry_is_capped_and_unsent_candidate_is_suppressed(reported, expected, kind):
    frame, dates = _frame(symbols=("A", "B", "C", "T"))
    frame.loc[(dates[0], ["A", "B", "T"]), "enter_held"] = 0.
    frame.loc[(dates[-2], ["A", "B", "T"]), "enter_held"] = 1.
    frame.loc[(dates[-1], "T"), ["C", "H"]] = 103.
    strategies = [
        _strategy("hold", symbols=("A", "B", "C"), quantity=10., max_positions=3,
                  entry_limit="C" if kind == "limit" else None, entry_stop="C" if kind == "stop" else None),
        _strategy("tracker", symbols=("T",), is_tracker=True),
    ]
    python, rust = [_orders(strategies, frame, core=core, qty_round_step=1., fill_corrections=[
        _fill("hold", "A", dates[-1], "entry", "buy", kind, reported, 97. if reported else None),
    ]) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    expected_positions = {"C": 10., **({"A": expected} if expected else {})}
    assert rust.positions.set_index("symbol").quantity.to_dict() == expected_positions
    assert set(rust.positions.entry_price) == {100.}
    tracker_curve = result_items(rust.result)[1]["equity_curve_alloc"]
    assert tracker_curve[-2] - tracker_curve[-3] == pytest.approx(6.)
    assert tracker_curve == result_items(python.result)[1]["equity_curve_alloc"]


def test_an_unsent_stop_limit_entry_the_bar_crosses_books_no_shares_on_a_covered_bar():
    """Live never sends a stop-limit entry, so the bar's fill feedback has no entry for it."""
    frame, dates = _frame(symbols=("A", "B"))
    frame["enter_held"] = 0.
    frame.loc[(dates[-2], "A"), "enter_held"] = 1.
    strategy = _strategy(entry_time="intraday", entry_stop="C", entry_limit="C + .4")
    for fills, held in ((None, ["A"]), ([_fill("hold", "B", dates[-1], "entry", "buy", "limit", 0.)], [])):
        python, rust = [_orders([strategy], frame, core=core, **({"fill_corrections": fills} if fills else {}))
                        for core in ("python", "rust_only")]
        _compare_export(python, rust)
        assert list(rust.positions.symbol) == held


def test_missed_live_entry_cannot_turn_an_unsent_candidate_into_a_position():
    frame, dates = _frame(symbols=("A", "B", "C"))
    frame.loc[(dates[0], ["A", "B"]), "enter_held"] = 0.
    frame.loc[(dates[-2], ["A", "B"]), "enter_held"] = 1.
    frame["score"] = np.tile([2., 1., 0.], len(dates))
    strategy = _strategy(setup_score="score", max_positions=2)
    preview = _orders([strategy], frame.loc[:dates[-2]], core="python")
    sent, = preview.orders.itertuples(index=False)
    assert sent.symbol == "A"
    fills = [{"order_key": sent.order_key, "filled_quantity": 0., "average_fill_price": None}]
    python, rust = [_orders([strategy], frame, core=core, fill_corrections=fills) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.positions.symbol) == ["C"]


@pytest.mark.parametrize("reported,remaining,expected", [
    (2., 5., [("market", 5., 100.)]),
    (8., 2., [("market", 5., 100.), ("stop", 3., 93.)]),
])
def test_exit_feedback_compares_total_model_exits_before_booking_excess(reported, remaining, expected):
    frame, dates = _frame(symbols=("A",))
    strategy = _strategy(quantity=10., exit_rule="last_real > 0", exit_time="this_close", exit_qty=".5")
    fills = [_fill("hold", "A", dates[-1], "exit", "sell", "stop", reported * .75, 92.),
             _fill("hold", "A", dates[-1], "exit", "sell", "limit", reported * .25, 96.)]
    python, rust = [_orders([strategy], frame, core=core, fill_corrections=fills) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.positions.quantity) == pytest.approx([remaining])
    for run in (python, rust):
        trades = result_items(run.result)[0]["trades"]
        completed = [trade for trade in trades if trade["exit_date"] < len(dates)]
        assert [(trade["exit_kind"], trade["shares"], trade["exit_price"]) for trade in completed] == expected


@pytest.mark.parametrize("side,transaction,sign", [("long", "sell", 1), ("short", "buy", -1)])
def test_equity_adjustment_follows_corrected_exit_and_its_costs(side, transaction, sign):
    frame, dates = _frame(symbols=("A",))
    strategy = _strategy(side=side, quantity=10.)
    python, rust = [_orders([strategy], frame, core=core,
                            fill_corrections=[_fill("hold", "A", dates[-1], "exit", transaction, "stop", 3., 90.)],
                            account_value={dates[-1]: 110_000.}, fee_model="commission", commission_fixed=2.,
                            stop_slip_bps=10., include_pnl_attribution=True)
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    expected_price = 90. * (1. - sign * .001)
    expected_before_flow = 100_000. + sign * 3. * (expected_price - 100.) - 4.
    assert rust.basis["completed_cash"] == pytest.approx(110_000. - sign * 700.)
    for run in (python, rust):
        result, = result_items(run.result)
        trade, = result["trades"]
        assert trade["exit_price"] == pytest.approx(expected_price)
        assert trade["exit_commission"] == pytest.approx(2.)
        assert result["pnl_attribution"]["external_flows"][-2] == pytest.approx(110_000. - expected_before_flow)


@pytest.mark.parametrize("form", ["target exit", "needs its fill price"])
def test_fill_corrections_refuse_unsupported_event(form):
    """A target owner steps on Rust since owner 563; its exit beyond the model needs its fill price, as on Python.
    A deferred exit fill (W5 #2) runs on Rust since 563 (tests/test_rust_close_inputs.py). A stop-limit entry's fill
    steps on Rust since W2-4 (a core with ``supports_orders_stop_limit_fills``; both cores in
    tests/test_live_stop_limit_entries_w2.py)."""
    frame, dates = _frame(symbols=("A",))
    strategy = _strategy()
    if form == "target exit":
        strategy = _strategy(position_mode="target", entry_setup="", exit_rule="", quantity_expr="2")
    fill = _fill("hold", "A", dates[-1], "exit", "sell", "market", 1.)
    with pytest.raises(RustFallbackRefused, match="needs its fill price" if form == "target exit" else form):
        _orders([strategy], frame, core="rust_only", fill_corrections=[fill])


@pytest.mark.parametrize("option", ["account_value", "fill_corrections", "missed_open_rows", "stale_symbols"])
def test_live_inputs_remain_refused_in_ordinary_rust_backtests(option):
    frame, dates = _frame()
    value = ({dates[1]: 100_000.} if option == "account_value" else {dates[1]: ["B"]} if option == "stale_symbols"
             else [dates[1]] if option == "missed_open_rows"
             else [_fill("hold", "A", dates[1], "entry", "buy", "market", 2.)])
    with pytest.raises(RustFallbackRefused, match=option):
        run_backtest([_strategy()], frame, 100_000., _realtest_options(core="rust_only", **{option: value}))


@pytest.mark.parametrize("option", ["close_decision_bar", "close_settlements"])
def test_live_close_inputs_run_on_rust_as_on_python(option):
    """Owner 563: the close step inputs run in Rust Orders mode (tests/test_rust_close_inputs.py has the cases)."""
    frame, dates = _frame()
    last = dates[-1]
    live_inputs = {
        "close_decision_bar": last,
        "close_settlements": {last: [{"owner": "hold", "symbol": "A", "action": "exit", "side": "long",
                                      "settled": 0., "intended": 2., "close_event": "fixture",
                                      "order_key": order_key("hold", "A", last, "exit", "sell", "market")}]},
    }
    python, rust = [_orders([_strategy()], frame, core=core, **{option: live_inputs[option]})
                    for core in ("python", "rust_only")]
    _compare_export(python, rust)
    pd.testing.assert_frame_equal(rust.close_decisions, python.close_decisions)
    assert rust.basis.get("close_settlements") == python.basis.get("close_settlements")


def test_step_session_refuses_by_name():
    frame, dates = _frame()
    step = StepSession(lambda end: _orders([_strategy()], frame.loc[:end],
                                          core="rust_only" if end == dates[-1] else "python"))
    step.advance(dates[-2])
    with pytest.raises(RustFallbackRefused, match="StepSession"):
        step.advance(dates[-1])


@pytest.mark.parametrize("core", [None, "rust"])
def test_orders_uses_python_without_a_strict_rust_request(core):
    frame, _ = _frame()
    orders = _orders([_strategy()], frame, core=core)
    item = result_items(orders.result)[0]
    if core == "rust":
        assert item["core_fallback"]["reason"] == "next-bar orders run on the Python engine"
    else:
        assert "core_fallback" not in item


def test_ordinary_backtest_keeps_end_liquidation():
    frame, _ = _frame()
    run = run_backtest([_strategy()], frame, 100_000., _realtest_options(core="rust_only"))
    assert run["core_path"] == "rust"
    assert [(trade["symbol"], trade["exit_kind"]) for trade in run["trades"]] == [("A", "eod"), ("B", "eod")]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_delist_day_keeps_a_later_intraday_bar_on_the_same_day(core):
    # Last real row is mid-session on the delist day: the 12:30 bar still trades.
    stamps = [*pd.date_range("2024-03-27 09:30", periods=7, freq="h"),
              *pd.date_range("2024-03-28 09:30", periods=3, freq="h")]
    index = pd.MultiIndex.from_product([stamps, ["A", "B"]], names=["date", "symbol"])
    frame = pd.DataFrame(dict(O=100., H=101., L=99., C=100., V=1000.), index=index)
    frame["enter_held"] = 0.
    frame.loc[(stamps[0], slice(None)), "enter_held"] = 1.
    orders = _orders([_strategy("p", exit_stop="C - 5")], frame, core=core, timeframe="1h",
                     instrument_metadata_by_symbol={"B": {"delist_date": "2024-03-28"}})
    assert orders.timestamp == pd.Timestamp("2024-03-28 12:30")
    assert orders.positions.set_index("symbol").quantity.to_dict() == pytest.approx({"A": 2., "B": 2.})
    assert orders.without_bar.empty
    stops = orders.orders.set_index("symbol")
    assert list(stops.index) == ["A", "B"]
    assert (stops.order_type == "stop").all() and stops.stop_price.to_list() == pytest.approx([95., 95.])
    assert not result_items(orders.result)[0]["trades"]


def test_delist_day_on_daily_data_still_settles_on_the_real_row():
    frame, dates = _frame()
    metadata = {"B": {"delist_date": dates[-1].date().isoformat()}}
    python, rust = [_orders([_strategy("p", exit_stop="C - 5")], frame, core=core,
                            instrument_metadata_by_symbol=metadata) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert list(rust.positions.symbol) == ["A"] and list(rust.orders.symbol) == ["A"]
    trade, = result_items(rust.result)[0]["trades"]
    assert (trade["symbol"], trade["exit_kind"], trade["exit_date"]) == ("B", "end_of_data", len(dates) - 1)


def build_broker_ready_provider():
    def compute(cache, matrices, context):
        ready = np.zeros_like(np.asarray(matrices["C"], dtype=float))
        if context["options"].get("account_value"):
            ready[-2:, :] = 1.0  # the last completed bar and the synthetic row
        return {"BROKER_READY": ready}

    return {"name": "broker_ready", "outputs": ["BROKER_READY"], "compute": compute}


def test_feature_providers_see_the_live_step_inputs_on_both_cores():
    # Review finding: Rust removed account_value before running providers, so a provider reading it differed.
    frame, dates = _frame()
    frame["enter_held"] = 0.
    strategies = [_strategy(entry_setup="BROKER_READY > 0")]
    options = dict(feature_providers=[f"{__name__}:build_broker_ready_provider"],
                   account_value={dates[-1]: 100_000.})
    python, rust = [_orders(strategies, frame, core=core, **options) for core in ("python", "rust_only")]
    _compare_export(python, rust)
    assert not rust.orders.empty


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_broker_exit_the_model_prices_below_zero_fails_loudly(core):
    """A broker-reported 3-share stop exit at 90 that StopSlip 100 prices at -10 cannot be booked: Python raises, and
    Rust must not drop the broker's exit silently (it reported all 10 shares held)."""
    frame, dates = _frame(symbols=("A",))
    strategy = _strategy(quantity=10., stop_slip="100")
    with pytest.raises(Exception, match="could not be applied"):
        _orders([strategy], frame, core=core,
                fill_corrections=[_fill("hold", "A", dates[-1], "exit", "sell", "stop", 3., 90.)])


def test_this_close_stop_limit_broker_fill_the_close_missed_books_as_the_limit():
    """A realtest ThisClose stop-limit entry whose close misses both legs (H 101, C 100 below the 102 stop) but whose
    Orders step has a physical "stop_limit" broker fill of 4 at 102.25 books kind "limit", 4 shares at 102.25 ([PY]
    _resolve_stop_limit books kind_="limit"; without the physical fill nothing books). Rust's close deferred path does
    the same (engine.rs "a broker fill the bar cannot place executed as the limit"), but Rust Orders mode still refuses
    close-time price entries by name (spec.py "price entries under the sequential selector or in Orders mode"): when
    that refusal goes, this case must run on both cores and agree."""
    frame, dates = _frame(symbols=("A",))
    frame["enter_held"] = 0.
    frame.loc[(dates[-2], "A"), "enter_held"] = 1.
    strategy = _strategy(entry_time="this_close", entry_stop="102", entry_limit="103", quantity=10.,
                         exit_rule="last_real > 0", exit_time="this_close")
    booked = []
    for physical in (4., 0.):
        fill = _fill("hold", "A", dates[-2], "entry", "buy", "stop_limit", 4., 102.25, physical_quantity=physical)
        run = _orders([strategy], frame, core="python", fill_corrections=[fill])
        booked.append([(trade["entry_kind"], trade["shares"], trade["entry_price"])
                       for trade in result_items(run.result)[0]["trades"]])
    assert booked == [[("limit", 4., 102.25)], []]
    with pytest.raises(RustFallbackRefused, match="ThisClose price entries under the sequential selector or in Orders"):
        _orders([strategy], frame, core="rust_only", fill_corrections=[fill])
