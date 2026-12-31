"""Stage 4a-R: futures backtests in target mode on the Rust core (roll costs and FuturesMargin).

E1: a target slot pays (long) or receives (short) the roll on its own side; the supplied form equals the Python loop
and the Python bar core, the authored form (refused by Python for target strategies) is hand-computed. E2: FuturesMargin in target mode keeps principal accounting; each target lot
freezes its collateral when it opens and the target cash check reads the native free cash. Python refuses FuturesMargin
on a target strategy, so those cases are hand-computed; the global maintenance model equals Python.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's recorded carry)

pytest.importorskip("photon_rust_core")


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _run(strategies, frame, capital, options, core, bar_core="off"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, capital, {**options, "core": core, "bar_core": bar_core})


def _target_row(result):
    return next(row for row in _rows(result) if row.get("target"))


def _fills(row):
    return [(f["bar_index"], f["symbol"], f["signed_quantity"]) for f in row["target"]["fills"]
            if f.get("record_type") != "target_external_fill"]


def _target(expr, timing="next_open", name="t0", **extra):
    return AdvancedStrategy(name=name, side="long", position_mode="target", entry_setup="", exit_rule="",
                            quantity_expr=expr, qty_type="shares", entry_time=timing, exit_time=timing, **extra)


def _same_as_python(strategies, frame, capital, options):
    """Rust (rust_only) equals the Python loop and the Python bar core on trades, curves and the target records."""
    rust = _run(strategies, frame, capital, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    for bar_core in ("off",):
        python = _run(strategies, frame, capital, options, "python", bar_core)
        report = compare_results(python, rust, kind="case")
        assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
        for a, b in zip(_rows(python), _rows(rust)):
            np.testing.assert_allclose(b["equity_curve"], a["equity_curve"], rtol=1e-12)
            assert b.get("roll_cash_flow", 0.0) == pytest.approx(a.get("roll_cash_flow", 0.0), rel=1e-12)
            assert b.get("maintenance_decisions") == a.get("maintenance_decisions")
        assert _fills(_target_row(python)) == _fills(_target_row(rust))
    return rust


# --- E1: roll costs on target slots ------------------------------------------------------------------------------

BARS = 10
# the target: long 2 from the bar-1 open, short 3 from the bar-5 open (a reversal), flat from the bar-9 open
TARGET = np.r_[np.full(4, 2.0), np.full(4, -3.0), np.zeros(2)]


def _roll_frame(basis):
    from photontest.futures_identity import (PreparedRollCosts, RollCostPolicy, attach_prepared_roll_costs,
                                             prepare_roll_cost_matrix)
    from tests.test_futures_roll_cost_preparation import START, _event

    dates = tuple(START + pd.Timedelta(days=i) for i in range(BARS))
    close = np.array([100., 101., 103., 102., 104., 106., 105., 107., 108., 108.])[:, None]
    if basis == "legacy_directional_gap":
        gap = np.zeros(BARS)
        gap[[3, 7]] = (2.0, -1.5)  # one roll while long, one while short
        prepared = PreparedRollCosts(matrix=gap[:, None], event_id_matrix=np.full((BARS, 1), "", dtype=object),
                                     event_ids=(), dataset_identities=(), policy_id="supplied-frame",
                                     timing="current_open", cost_basis=basis)
    else:
        prepared = prepare_roll_cost_matrix(events=tuple(_event(effective_days=day) for day in (3, 7)), dates=dates,
                                            symbols=("ES",), reference_prices=close,
                                            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1),
                                            engine_point_value=50)
    mats = attach_prepared_roll_costs({**{name: close.copy() for name in "OHLC"}, "V": np.full_like(close, 1e6),
                                       "tq": TARGET[:, None]}, prepared)
    frame = pd.DataFrame({key: value[:, 0] for key, value in mats.items() if isinstance(value, np.ndarray)},
                         index=pd.MultiIndex.from_product([pd.to_datetime(dates), ["ES"]], names=["date", "symbol"]))
    frame.attrs.update({key: value for key, value in mats.items() if not isinstance(value, np.ndarray)})
    return frame


ROLL_OPTIONS = {"point_value": 50, "selector_mode": "realtest", "liquidate_on_end": True, "roll_cost_policy": "apply",
                "account_ledger_audit": True, "fee_model": "commission", "commission_fixed": 1.0}


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
@pytest.mark.parametrize("basis", ("legacy_directional_gap", "absolute_notional_v1"))
def test_supplied_roll_cost_on_target_slots_equals_python(basis, timing):
    frame = _roll_frame(basis)
    rust = _target_row(_same_as_python([_target("tq", timing)], frame, 100_000.0, ROLL_OPTIONS))
    flow = rust["roll_cash_flow"]
    if basis == "legacy_directional_gap":
        # held at both rolls: long 2 pays 2.00 x 2 x 50 = 200; short 3 receives -1.50 on its own side: pays 225
        assert flow == pytest.approx(-425.0)
    else:
        assert flow < 0.0  # an absolute notional debit on both sides


def test_authored_roll_cost_on_target_slots():
    from photontest.futures_identity import RollCostPolicy, attach_prepared_roll_costs, prepare_roll_cost_matrix
    from tests.test_futures_roll_cost_preparation import START, _event

    dates = tuple(START + pd.Timedelta(days=i) for i in range(BARS))
    close = np.full((BARS, 1), 100.0)
    prepared = prepare_roll_cost_matrix(events=tuple(_event(effective_days=day) for day in (3, 7)), dates=dates,
                                        symbols=("ES",), reference_prices=close,
                                        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=0),
                                        engine_point_value=50)
    mats = attach_prepared_roll_costs({**{name: close.copy() for name in "OHLC"}, "V": np.full_like(close, 1e6),
                                       "tq": TARGET[:, None]}, prepared)
    frame = pd.DataFrame({key: value[:, 0] for key, value in mats.items() if isinstance(value, np.ndarray)},
                         index=pd.MultiIndex.from_product([pd.to_datetime(dates), ["ES"]], names=["date", "symbol"]))
    frame.attrs.update({key: value for key, value in mats.items() if not isinstance(value, np.ndarray)})
    strategy = _target("tq", roll_cost="Shares * 13.75")
    options = {key: value for key, value in ROLL_OPTIONS.items() if key != "roll_cost_policy"}
    # the Python engine refuses an authored RollCost on a target strategy: hand-computed
    with pytest.raises(ValueError, match="authored RollCost does not support target strategies"):
        _run([strategy], frame, 100_000.0, options, "python")
    row = _target_row(_run([strategy], frame, 100_000.0, options, "rust_only"))
    assert row["core_path"] == "rust"
    assert _fills(row) == [(1, "ES", 2.0), (5, "ES", -5.0), (9, "ES", 3.0)]
    # 2 contracts held at the first roll (long), 3 at the second (short): 13.75 x 5 dollars; three 1.00 commissions
    assert row["roll_cash_flow"] == pytest.approx(-68.75)
    assert row["equity_curve"][-1] == pytest.approx(100_000.0 - 68.75 - 3.0)


# --- E2: FuturesMargin in target mode ----------------------------------------------------------------------------

def _book(columns, bars):
    dates = pd.date_range("2024-01-01", periods=bars, freq="B", name="date")
    return pd.concat([pd.DataFrame(data, index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
                      for symbol, data in columns.items()]).sort_index()


def test_strategy_futures_margin_beside_a_target_sleeve_reads_the_collateral():
    # 100 contracts at 100 with FuturesMargin 800 hold 80,000 of collateral: the native free cash is 20,000 (cash
    # 90,000 + the 10,000 principal back - 80,000), so the target's 500 STK at 100 is clipped to 200. (Python's target
    # check reads the plain cash, 90,000, and buys 500: a Python gap.)
    price = np.full(6, 100.0)
    frame = _book({"FUT": dict(O=price, H=price, L=price, C=price, V=1e6),
                   "STK": dict(O=price, H=price, L=price, C=price, V=1e6)}, 6)
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "liquidate_on_end": False}
    for compounded in (False, True):
        futures = AdvancedStrategy(name="fut", side="long", entry_setup="BarNum == 1", exit_rule="False",
                                   entry_time="next_open", exit_time="next_open", qty_type="shares", quantity=100,
                                   futures_margin="800", symbols=["FUT"], realtest_compounded=compounded)
        target = _target("If(BarNum >= 3, 500, 0)", symbols=["STK"])  # after the futures entry at the bar-1 open
        row = _target_row(_run([futures, target], frame, 100_000.0, options, "rust_only"))
        assert row["core_path"] == "rust"
        assert _fills(row) == [(3, "STK", 200.0)]
        python = _target_row(_run([futures, target], frame, 100_000.0, options, "python"))
        assert _fills(python) == [(3, "STK", 500.0)]


# FUT at 1000, then 2000 from bar 2; point value 5; FuturesMargin 10 x the decision row's close per contract, frozen
# per lot. Capital 100,000 without compounding: the free cash is 100,000 less the held collateral.
FUT_CLOSE = np.r_[1000.0, 1000.0, np.full(9, 2000.0)]
FUT_TARGET = np.r_[12.0, 12.0, 12.0, 12.0, 4.0, 7.0, 7.0, -6.0, -6.0, -6.0, -6.0]


def _margin_book(**extra):
    frame = _book({"FUT": dict(O=FUT_CLOSE, H=FUT_CLOSE, L=FUT_CLOSE, C=FUT_CLOSE, V=1e6, tq=FUT_TARGET)},
                  len(FUT_CLOSE))
    strategy = _target("tq", futures_margin="10 * C", **extra)
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False}
    return [strategy], frame, options


def test_target_lots_freeze_their_collateral():
    # bar 1: 12 asked, 10 x 10,000 fit the 100,000. Bars 2-4: no room for more. Bar 5: sells 6 (FIFO), 40,000 held.
    # Bar 6: 3 more at 20,000 each fit exactly (the 4 old lots keep 10,000; at today's unit only 1 would fit).
    # Bar 8: the reversal closes 7 and opens 5 short at 20,000 (6 would need 120,000).
    strategies, frame, options = _margin_book()
    row = _target_row(_run(strategies, frame, 100_000.0, options, "rust_only"))
    assert row["core_path"] == "rust"
    assert _fills(row) == [(1, "FUT", 10.0), (5, "FUT", -6.0), (6, "FUT", 3.0), (8, "FUT", -12.0)]
    # principal accounting, so the P&L is the plain one: 6 and then 4 contracts sold 1,000 points above entry
    assert row["equity_curve"][-1] == pytest.approx(100_000.0 + (6 + 4) * 1000 * 5)


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
def test_a_target_formula_reads_the_native_free_cash(timing):
    # 5 contracts at 1,000 (point value 5) with FuturesMargin 10,000: the free cash goes from 100,000 to 50,000, so the
    # target holds 5. (The plain cash after the fill is 75,000: a formula reading it would close the position.)
    close = np.full(6, 1000.0)
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=1e6)}, 6)
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False}
    strategy = _target("IIF(Cash == 100000 or Cash == 50000, 5, 0)", timing, futures_margin="10000")
    row = _target_row(_run([strategy], frame, 100_000.0, options, "rust_only"))
    assert _fills(row) == [(1 if timing == "next_open" else 0, "FUT", 5.0)]


def test_an_unavailable_futures_margin_drops_only_that_opening():
    # FUT2's FuturesMargin is n/a (NaN) on rows 0-2: its opening is dropped there (futures_margin_unavailable) and
    # opens from the bar-4 open; FUT1 opens at the bar-1 open as if FUT2 were not there
    close = np.full(8, 1000.0)
    na = np.r_[np.full(3, np.nan), np.full(5, 1000.0)]
    frame = _book({"FUT1": dict(O=close, H=close, L=close, C=close, V=1e6, mg=1000.0),
                   "FUT2": dict(O=close, H=close, L=close, C=close, V=1e6, mg=na)}, 8)
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False}
    row = _target_row(_run([_target("2", futures_margin="mg")], frame, 100_000.0, options, "rust_only"))
    assert row["core_path"] == "rust"
    assert _fills(row) == [(1, "FUT1", 2.0), (4, "FUT2", 2.0)]


def test_futures_margin_reads_the_side_the_lot_opens():
    # a long-declared target that goes short 4: FuturesMargin 30,000 for a short, 10,000 for a long, so 3 fit on
    # 100,000 (reading the declared side, 4 would)
    close = np.full(6, 1000.0)
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=1e6)}, 6)
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False}
    row = _target_row(_run([_target("-4", futures_margin="IIF(Side < 0, 30000, 10000)")], frame, 100_000.0, options,
                           "rust_only"))
    assert _fills(row) == [(1, "FUT", -3.0)]


def test_imported_economics_without_margin_keep_the_plain_cash():
    # imported RealTest economics mark the symbol as futures with margin 0: no collateral, so the target cash check
    # reads the plain cash, as on Python. 30 contracts at 100 x 50 ask 150,000 of 100,000; with a 1.00 commission 19 fit
    # (20 would leave -1.00 of cash).
    close = np.full(6, 100.0)
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=1e6)}, 6)
    options = {"realtest_data_bindings": {"economics": True}, "liquidate_on_end": True, "fee_model": "commission",
               "commission_fixed": 1.0,
               "instrument_metadata_by_symbol": {"FUT": {"asset_class": "futures", "margin": 0.0, "point_value": 50.0,
                                                         "price_currency": "USD"}}}
    rust = _target_row(_same_as_python([_target("30")], frame, 100_000.0, options))
    assert _fills(rust)[0] == (1, "FUT", 19.0)


@pytest.mark.parametrize("maintenance", (False, True))
def test_orders_runs_refuse_futures_margin_with_target_owners(maintenance):
    from photontest.engine.orders_mode import emit_next_bar_orders
    from photontest.engine.rust.dispatch import RustFallbackRefused

    close = np.full(6, 1000.0)
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=1e6)}, 6)
    options = {"selector_mode": "realtest", "point_value": 5, "liquidate_on_end": False, "rt_source_lifecycle": True,
               "core": "rust_only"}
    if maintenance:  # the maintenance model's scalar
        options["futures_margin"] = 500.0
        strategy = _target("2")
    else:
        strategy = _target("2", futures_margin="1000")
    with pytest.raises(RustFallbackRefused, match="futures margin in an Orders run"):
        emit_next_bar_orders([strategy], frame, 100_000.0, options)


def test_python_refuses_futures_margin_on_a_target_strategy():
    strategies, frame, options = _margin_book()
    with pytest.raises(ValueError, match="FuturesMargin collateral does not support target strategies"):
        _run(strategies, frame, 100_000.0, options, "python")


@pytest.mark.parametrize("mode", ("warn_only", "schedule_conservative"))
def test_maintenance_model_covers_target_slots_like_python(mode):
    # the global futures_margin maintenance model: a target long that loses the account below the requirement;
    # schedule_conservative liquidates the target slot at the next open (and the target buys it back, as on Python)
    # 5 contracts fit 10,000 at 100 (point value 20); at 20 the equity, 2,000, is below 5 x 500 x 0.9
    close = np.r_[np.full(4, 100.0), np.full(8, 20.0)]
    frame = _book({"ES": dict(O=close, H=close, L=close, C=close, V=1e6)}, len(close))
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 20.0, "futures_margin": 500.0,
               "maintenance_margin_frac": 0.9, "maintenance_action_mode": mode, "liquidate_on_end": True}
    rust = _target_row(_same_as_python([_target("9")], frame, 10_000.0, options))
    statuses = {d["status"] for d in rust["maintenance_decisions"]}
    assert "satisfied" in statuses and statuses - {"satisfied"}
    if mode == "schedule_conservative":
        assert any(f["execution_boundary"] == "maintenance_liquidation" for f in rust["target"]["fills"])


def test_a_margin_sale_of_a_target_pays_the_open_slip():
    # the case above; the forced sale is a market order at the open of 20: OpenSlip takes 0.5 off, not Slippage's 0.1
    close = np.r_[np.full(4, 100.0), np.full(8, 20.0)]
    frame = _book({"ES": dict(O=close, H=close, L=close, C=close, V=1e6)}, len(close))
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 20.0, "futures_margin": 500.0,
               "maintenance_margin_frac": 0.9, "maintenance_action_mode": "schedule_conservative", "liquidate_on_end": True}
    rust = _target_row(_same_as_python([_target("9", slippage="0.1", open_slip="0.5")], frame, 10_000.0, options))
    sales = [f["execution_price"] for f in rust["target"]["fills"] if f["execution_boundary"] == "maintenance_liquidation"]
    assert sales and all(price == pytest.approx(19.5) for price in sales)


def test_target_futures_book_with_roll_costs_and_margin_runs_on_rust():
    frame = _roll_frame("legacy_directional_gap")
    options = {**ROLL_OPTIONS, "allocator_mode": "realtest"}
    strategy = _target("tq", futures_margin="1500", realtest_compounded=True)
    row = _target_row(_run([strategy], frame, 100_000.0, options, "rust_only"))
    assert row["core_path"] == "rust" and row.get("core_fallback") is None
    assert row["roll_cash_flow"] == pytest.approx(-425.0)
    assert _fills(row)[0] == (1, "ES", 2.0)


def test_a_carried_opening_keeps_its_decisions_margin_unit():
    # FuturesMargin 10 x the decision row's close: 10,000 per contract on row 0. The volume cap (10% of row 0's 10)
    # fills 1 of the 2 at the bar-1 open; the other carries on with no new target change and keeps the decision's
    # 10,000, so it fits the 15,000 left at the bar-2 open (at row 1's 20,000 it would not)
    close = np.r_[1000.0, np.full(5, 2000.0)]
    volume = np.r_[10.0, np.full(5, 1e6)]
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=volume)}, len(close))
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False,
               "max_volume_participation": 0.1}
    row = _target_row(_run([_target("2", futures_margin="10 * C")], frame, 25_000.0, options, "rust_only"))
    assert row["core_path"] == "rust"
    assert _fills(row) == [(1, "FUT", 1.0), (2, "FUT", 1.0)]


def test_a_carried_opening_keeps_its_unit_beside_an_adjustment_that_rounds_to_zero():
    # as above, but the target moves to 2.4 on row 1: that adjustment rounds to no contract, so it is no new decision
    # and the carried contract keeps row 0's 10,000 at the bar-2 open
    close = np.r_[1000.0, np.full(5, 2000.0)]
    volume = np.r_[10.0, np.full(5, 1e6)]
    target = np.r_[2.0, np.full(5, 2.4)]
    frame = _book({"FUT": dict(O=close, H=close, L=close, C=close, V=volume, tq=target)}, len(close))
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "point_value": 5, "liquidate_on_end": False,
               "max_volume_participation": 0.1}
    row = _target_row(_run([_target("tq", futures_margin="10 * C")], frame, 25_000.0, options, "rust_only"))
    assert row["core_path"] == "rust"
    assert _fills(row) == [(1, "FUT", 1.0), (2, "FUT", 1.0)]
