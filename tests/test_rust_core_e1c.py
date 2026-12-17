"""E1c: QtyFinal and QtyPrice: FillPrice on the Rust core, strictly against Python (ENGINE_PARITY_PLAN.md E1c;
[PY] driver._apply_qty_final_with_context, _fill_one_entry, kernel._fill_scheduled / _fill_pending).

Every strict case compares exactly (== on numbers): trades, commissions, the equity curve and the warnings."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held
from tests.test_rust_core_slice import OPTIONS, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

CASH = {**OPTIONS, "allow_negative_free_cash": False}
REFUSED = {**OPTIONS, "include_refused_entries": True}


def _exact(rows):
    trades = [tuple(t[key] for key in ("strategy", "symbol", "entry_date", "exit_date", "shares", "entry_price",
                                       "exit_price", "entry_commission", "exit_commission", "pnl", "qty_in", "qty_out")
                    if key in t)
              for row in rows for t in row.get("trades", [])]
    curves = [np.asarray(row.get("equity_curve"), dtype=float).tobytes() for row in rows]
    return trades, curves, [row.get("final_equity") for row in rows]


def _strict(build, options, seed=0, gaps=0.0, frame=None, exact=True):
    frame = _frame(seed, gaps=gaps) if frame is None else frame
    reference = result_items(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", exact=exact, expected=case1)
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    assert [row.get("engine_warnings", []) for row in candidate] == [
        row.get("engine_warnings", []) for row in reference]
    if exact:
        assert _exact(candidate) == _exact(reference)
    assert [row.get("refused_entries") for row in candidate] == [row.get("refused_entries") for row in reference]
    assert any(row.get("trades") for row in reference if row["strategy_name"] != "PORTFOLIO")
    return reference, candidate


def _warned(rows, handler):
    return any(w.get("handler") == handler for row in rows for w in row.get("build_warning_details") or [])


# ------------------------------------------------------------------------------------------------------- QtyFinal

QTY_FINAL = {
    # QtyType Shares: the formula replaces the size; Shares is the size before it
    "shares_half": dict(qty_type="shares", quantity=60, qty_final="if(C > C[1], Shares * 0.5, Shares + 7)"),
    # QtyType Money and Percent: in QtyType units, converted at the fill price
    "money": dict(qty_type="money", quantity=9000, qty_final="if(C > MA(C, 5), 4000, 12000)"),
    "percent": dict(qty_type="percent", quantity=0.1, qty_final="if(C > C[1], 0.05, 0.25)"),
    # the strategy's sizing equity and its cash
    "equity_cash": dict(qty_type="money", quantity=9000, qty_final="Min(Equity * 0.08, Cash * 0.5) * Side"),
    # zero and negative values size nothing
    "zero": dict(qty_type="shares", quantity=50, qty_final="if(C > C[1], 0, if(C < C[2], -5, Shares))"),
}


def _pair(**over):
    long_ = {k: v for k, v in over.items()}
    return lambda: [_strategy("A", "long", qty_price=None, max_positions=4, max_per_turn=2, **long_),
                    _strategy("B", "short", qty_price=None, max_positions=3, **long_)]


@pytest.mark.parametrize("form", sorted(QTY_FINAL))
@pytest.mark.parametrize("entry", ["limit", "market"])
@pytest.mark.parametrize("options", [OPTIONS, CASH], ids=["negcash", "cashclip"])
def test_qty_final_forms(form, entry, options):
    over = dict(QTY_FINAL[form])
    if entry == "market":
        over.update(entry_limit=None, entry_time="next_open")
    _strict(_pair(**over), options, seed=1)


@pytest.mark.parametrize("seed,gaps", [(0, 0.0), (2, 0.03), (3, 0.06)])
def test_qty_final_on_gapped_data_with_refusal_report(seed, gaps):
    # gap opens fill price orders at the open; the refusal report lists QtyFinal's zero sizes in fill order
    _strict(_pair(qty_type="money", quantity=9000, qty_final="if(C > C[1], 0, 5000)"), {**CASH, **REFUSED},
            seed=seed, gaps=gaps)


def test_nan_qty_final_warns_and_sizes_nothing():
    reference, _ = _strict(_pair(qty_type="shares", quantity=40, qty_final="if(C > C[1], NaN, Shares)"), REFUSED,
                           seed=0)
    assert _warned(reference, "qty_final_eval")


def test_nan_qty_final_of_resting_orders():
    # resting limit orders take QtyFinal at their order price on the creation bar (a NaN drops the order)
    def build():
        return [_strategy("D", "long", qty_price=None, decision_timeframe="1d", entry_setup="C < C[1] and V > 0",
                          entry_limit="C - 0.01 * C", exit_rule="bars_held >= 3", max_positions=3, max_per_turn=99,
                          qty_type="percent", quantity=0.1, qty_final="if(C > MA(C, 3), NaN, 0.08)")]
    reference, _ = _strict(build, REFUSED, seed=1)
    assert _warned(reference, "qty_final_eval")


@pytest.mark.parametrize("step", [1.0, 5.0])
def test_qty_final_rounds_to_the_quantity_step(step):
    _strict(_pair(qty_type="money", quantity=9000, qty_final="if(C > C[1], 3333.3, 7777.7)"),
            {**CASH, "qty_round_step": step}, seed=0)


def test_qty_final_with_strategy_qty_round():
    _strict(_pair(qty_type="percent", quantity=0.1, qty_final="0.13", qty_round=10.0), CASH, seed=2, gaps=0.03)


def test_qty_final_daily_resting_and_market_orders():
    def build():
        return [_strategy("D", "long", qty_price=None, decision_timeframe="1d", entry_setup="C < C[1] and V > 0",
                          entry_limit="C - 0.01 * C", exit_rule="bars_held >= 2", max_positions=3, max_per_turn=99,
                          qty_type="percent", quantity=0.1, qty_final="if(C > MA(C, 3), 0.03, 0.09)"),
                _strategy("M", "short", qty_price=None, decision_timeframe="1d", entry_limit=None,
                          entry_time="next_open", entry_setup="C > C[1] and V > 0", exit_rule="bars_held >= 2",
                          max_positions=2, max_per_turn=99, qty_final="Shares * 0.6")]
    _strict(build, CASH, seed=0, gaps=0.03)


def test_qty_final_with_partial_exits():
    _strict(_pair(qty_type="shares", quantity=80, qty_final="if(C > C[1], Shares * 0.5, Shares)",
                  exit_qty="if(bars_held >= 3, 1, 0.5)", exit_rule="bars_held >= 2"), CASH, seed=1)


@pytest.mark.parametrize("caps", [{"max_gross_exposure": 0.3}, {"max_net_exposure": 0.15, "exposure_mode": "weight"},
                                  {"max_invested": 25_000.0}])
def test_qty_final_with_account_caps_and_reduce(caps):
    _strict(_pair(qty_type="percent", quantity=0.12, qty_final="if(C > C[1], 0.06, 0.2)", reduce=True, qty_round=None),
            {**CASH, **caps, "exposure_mode": "weight"}, seed=0)


def test_qty_final_with_separate_strategy_cash():
    # within the compare's tolerance: separate strategy cash differs in the last bits on main already (the strategy
    # cash sum order, ENGINE_PARITY_PLAN.md item F); the trades are equal
    _strict(_pair(qty_type="money", quantity=9000, qty_final="if(C > C[1], Cash * 0.1, 4000)"),
            {**CASH, "shared_cash": False}, seed=1, exact=False)


def test_qty_final_on_a_tracker():
    def build():
        return [_strategy("A", "long", qty_price=None, qty_type="money", quantity=9000, qty_final="12000"),
                _strategy("T", "long", qty_price=None, is_tracker=True, qty_type="money", quantity=9000,
                          qty_final="if(C > C[1], 30000, 2000)")]
    _strict(build, CASH, seed=0)


# --------------------------------------------------------------------------------------------- QtyPrice: FillPrice

@pytest.mark.parametrize("qty", [dict(qty_type="percent", quantity=0.15), dict(qty_type="money", quantity=12_000),
                                 dict(qty_type="shares", quantity=90)], ids=["percent", "money", "shares"])
@pytest.mark.parametrize("entry", ["limit", "stop", "market"])
@pytest.mark.parametrize("seed,gaps", [(0, 0.0), (2, 0.04)])
def test_fill_price_sizing(qty, entry, seed, gaps):
    # gap opens fill price orders away from their level: the size follows the fill price
    over = dict(qty, qty_price="fill_price", slippage="0.002 * FillPrice")
    if entry == "market":
        over.update(entry_limit=None, entry_time="next_open")
    elif entry == "stop":
        over.update(entry_limit=None)
    def build():
        a = dict(over, **({"entry_stop": "C + 0.003 * C"} if entry == "stop" else {}))
        b = dict(over, **({"entry_stop": "C - 0.003 * C"} if entry == "stop" else {}))
        return [_strategy("A", "long", max_positions=4, max_per_turn=2, **a),
                _strategy("B", "short", max_positions=3, **b)]
    _strict(build, CASH, seed=seed, gaps=gaps)


def test_fill_price_resting_daily_orders_are_refused():
    sts = [_strategy("D", "long", qty_price="fill_price", decision_timeframe="1d", entry_setup="C < C[1] and V > 0",
                     entry_limit="C - 0.01 * C", max_per_turn=99)]
    with pytest.raises(RustFallbackRefused, match="QtyPrice: FillPrice on a strategy clock"):
        run_backtest(sts, _frame(0), 100_000., {**OPTIONS, "core": "rust_only"})


def test_fill_price_resting_orders_resize_at_their_fill():
    # limit orders below the market rest for several bars (entry_order_days); each fills at a later bar's price
    def build():
        return [_strategy("A", "long", qty_price="fill_price", entry_limit="C - 0.012 * C", max_positions=5,
                          max_per_turn=3, qty_type="money", quantity=10_000),
                _strategy("B", "long", qty_price=None, entry_limit="C - 0.012 * C", max_positions=5, max_per_turn=3,
                          qty_type="money", quantity=10_000)]
    _strict(build, {**CASH, "entry_order_days": 4}, seed=1, gaps=0.03)


def test_fill_price_with_nan_static_quantity_on_resting_orders():
    def build():
        return [_strategy("A", "long", qty_price="fill_price", entry_limit="C - 0.012 * C", max_positions=5,
                          max_per_turn=3, qty_type="money", quantity_expr="if(C > MA(C, 4), NaN, 9000)")]
    _strict(build, {**CASH, **REFUSED, "entry_order_days": 4}, seed=0)


@pytest.mark.parametrize("entry", ["limit", "market"])
def test_fill_price_with_qty_final(entry):
    over = dict(qty_type="money", quantity=12_000, qty_price="fill_price",
                qty_final="if(C > C[1], Shares * 0.5, NaN)")
    if entry == "market":
        over.update(entry_limit=None, entry_time="next_open")
    def build():
        return [_strategy("A", "long", max_positions=4, max_per_turn=2, **over),
                _strategy("B", "short", max_positions=3, **over)]
    reference, _ = _strict(build, {**CASH, **REFUSED, "entry_order_days": 3}, seed=0)
    assert _warned(reference, "qty_final_eval")


# ------------------------------------------------------------------------------------- refusals and Python errors

def test_qty_final_reading_the_fill_price_stays_a_python_error():
    # the QtyFinal field contract has no fill yet: Python refuses FillPrice there; the Rust request falls back
    sts = [_strategy("A", "long", qty_price=None, qty_final="Shares * FillPrice / 100")]
    with pytest.raises(ValueError, match="qty_final does not support runtime identifiers"):
        run_backtest(sts, _frame(0), 100_000., {**OPTIONS, "core": "rust"})


@pytest.mark.parametrize("over,options,reason", [
    (dict(qty_final="Shares", entry_limit=None, entry_time="next_open", max_per_turn=None),
     {"selector_mode": "sequential", "allocator_mode": "sequential", "rt_selection_mode": "default"},
     "QtyFinal with the sequential selector"),
    (dict(qty_final="Shares", entry_limit=None, entry_time="this_close"), {}, "QtyFinal with close entries"),
    (dict(qty_price="fill_price", entry_limit=None, entry_time="this_close"), {},
     "QtyPrice: FillPrice with close entries"),
    (dict(qty_final="Shares"), {"enable_leverage": True, "max_leverage": 1.5},
     "QtyFinal with leverage or capital sizing"),
    (dict(qty_final="Shares"), {"capital_factor": 0.5}, "QtyFinal with leverage or capital sizing"),
    (dict(qty_final="Shares", allow_pyramid=True, max_pyramid=2, entry_limit=None, entry_time="next_open"), {},
     "QtyFinal with pyramiding"),
    (dict(qty_final="Shares"), {"stats_groups": {"G": {"strategies": ["A"], "max_entries": 1}}},
     "QtyFinal with StatsGroup caps"),
    (dict(qty_final="Shares * PosCount"), {}, "qty_final reads"),
    (dict(qty_price="fill_price", quantity_expr="Equity * 0.1", qty_type="money"), {},
     "QtyPrice: FillPrice with a runtime Quantity formula"),
])
def test_other_forms_keep_named_refusals(over, options, reason):
    sts = [_strategy("A", "long", **{"qty_price": None, **over})]
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(sts, _frame(0), 100_000., {**OPTIONS, **options, "core": "rust_only"})
