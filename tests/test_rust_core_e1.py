"""E1: strategy-equity sizing and per-sleeve capital on the Rust core, strictly against Python
(ENGINE_PARITY_PLAN.md E1; [PY] driver._alloc_basis_values, _strategy_equity_at_prices, capital_sizing).

The sizing basis (use_combined_equity, allocation_basis, allocation_scale) and cash ownership (shared_cash) are
separate switches: the cases run strategy-equity sizing on one shared account."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.normalize import normalize_expression
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held
from tests.test_rust_core_slice import OPTIONS, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _trade_keys(rows, meta=True):
    return [(row["strategy_name"], t["symbol"], str(t["entry_date"]), str(t["exit_date"]), t["entry_price"],
             t["exit_price"], t["shares"]) + ((t.get("fraction"), t.get("allocation_basis")) if meta else ())
            for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _split_frame(seed, gaps=0.0):
    """A 2:1 split of S1 at bar 100 (raw prices halve from that bar on)."""
    frame = _frame(seed, gaps=gaps).copy()
    frame["split_ratio"] = 1.0
    dates = frame.index.get_level_values("date").unique()
    after = (frame.index.get_level_values("symbol") == "S1") & (frame.index.get_level_values("date") >= dates[100])
    for column in ("O", "H", "L", "C"):
        frame.loc[after, column] = frame.loc[after, column] / 2.0
    first = frame.index[after][0]
    frame.loc[first, "split_ratio"] = 2.0
    frame.attrs.update(_frame(seed).attrs)
    return frame


def _strict(build, options, seed=0, gaps=0.0, frame=None, trades=True, meta=True):
    frame = _frame(seed, gaps=gaps) if frame is None else frame
    reference = result_items(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    assert [row.get("engine_warnings", []) for row in candidate] == [
        row.get("engine_warnings", []) for row in reference]
    assert _trade_keys(candidate, meta) == _trade_keys(reference, meta)
    assert bool(_trade_keys(reference)) == trades
    return reference, candidate


def _rt(expression):
    return normalize_expression(expression, source="realtest")


def _with(strategies, **attrs):
    """Set allocation_basis/allocation_scale (per strategy name) on built strategies."""
    for st in strategies:
        for key, values in attrs.items():
            if st.name in values:
                setattr(st, key, values[st.name])
    return strategies


def _sleeves(**over):
    return lambda: [_strategy("A", "long", allocation=0.4, qty_price=None, **over),
                    _strategy("B", "short", allocation=0.6, qty_price=None, quantity=0.05, max_positions=2, **over)]


def _unallocated():
    return [_strategy("A", "long", qty_price=None, entry_limit=None, entry_time="next_open", max_per_turn=2),
            _strategy("B", "long", qty_price=None, entry_setup="C > C[1] * 1.004 and V > 0", max_positions=2)]


def _daily_resting():
    # daily orders rest through the next day: their size is frozen on the decision bar's basis
    return [_strategy("D", "long", allocation=0.5, qty_price=None, decision_timeframe="1d",
                      entry_setup="C < C[1] and V > 0", entry_limit="C - 0.01 * C",
                      exit_rule="C > C[1] or bars_held == 2", max_positions=3, max_per_turn=99),
            _strategy("H", "short", allocation=0.3, qty_price=None)]


SEPARATE_BASIS = {**OPTIONS, "use_combined_equity": False}


# ---------------------------------------------------------------------------------------------- E1a: sizing basis

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("build", [_sleeves(), _sleeves(entry_limit=None, entry_time="next_open"), _unallocated,
                                   _daily_resting], ids=["limit", "market", "unallocated", "daily"])
def test_strategy_equity_sizing_with_shared_cash(build, seed):
    _strict(build, SEPARATE_BASIS, seed=seed, gaps=0.03 if seed == 2 else 0.0)


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("basis,scale", [("own", 1.0), ("own", 0.5), ("start", 1.0), ("start", 1.5),
                                         ("combined", 0.5)])
def test_allocation_basis_sizes_like_python(basis, scale, combined):
    def build():
        return _with(_sleeves()(), allocation_basis={"A": basis, "B": basis}, allocation_scale={"A": scale, "B": scale})
    _strict(build, {**OPTIONS, "use_combined_equity": combined}, seed=1)


@pytest.mark.parametrize("combined", [True, False])
def test_mixed_allocation_bases_on_unallocated_strategies(combined):
    # alloc_own_offset: without strategy allocations the own and start bases sit on the account start
    def build():
        return _with(_unallocated(), allocation_basis={"A": "own", "B": "start"}, allocation_scale={"B": 0.7})
    _strict(build, {**OPTIONS, "use_combined_equity": combined}, seed=0)


@pytest.mark.parametrize("basis", [None, "own", "start"])
def test_equity_read_in_quantity_is_the_strategy_basis(basis):
    def build():
        sts = [_strategy("A", "long", allocation=0.5, qty_price=None, qty_type="money", quantity_expr="Equity * 0.2"),
               _strategy("B", "short", allocation=0.3, qty_price=None, qty_type="money",
                         quantity_expr="Equity * 0.1", max_positions=2)]
        return _with(sts, allocation_basis={"A": basis} if basis else {})
    _strict(build, SEPARATE_BASIS, seed=0)


def test_negative_sleeve_equity_sizes_nothing():
    # B's own equity goes below zero on the shared account (losses beyond its sleeve): it sizes zero shares from then
    def build():
        return [_strategy("A", "long", allocation=0.6, qty_price=None),
                _strategy("B", "short", allocation=0.05, qty_price=None, qty_type="money",
                          quantity_expr="Equity * 30", max_positions=6, max_per_turn=3)]
    reference, _ = _strict(build, SEPARATE_BASIS, seed=0)
    assert min(np.asarray(reference[1]["equity_curve_alloc"], dtype=float)) < 0.0


def test_percent_sizing_of_a_negative_sleeve_is_zero():
    def build():
        return [_strategy("A", "long", allocation=0.6, qty_price=None),
                _strategy("B", "short", allocation=0.05, qty_price=None, qty_type="money",
                          quantity_expr="Equity * 30", max_positions=6, max_per_turn=3),
                _strategy("C", "short", allocation=0.05, qty_price=None, quantity=1.0, max_positions=6)]
    _strict(build, {**SEPARATE_BASIS, "allow_negative_free_cash": True}, seed=0)


@pytest.mark.parametrize("basis", [None, "own"])
def test_long_flat_sleeve(basis):
    # F never trades: its own equity stays at its sleeve; A sizes from its own
    def build():
        sts = [_strategy("A", "long", allocation=0.5, qty_price=None),
               _strategy("F", "long", allocation=0.5, qty_price=None, entry_setup="C < 0")]
        return _with(sts, allocation_basis={"F": basis, "A": basis} if basis else {})
    _strict(build, SEPARATE_BASIS, seed=1)


def test_nan_quantity_with_strategy_equity():
    def build():
        return [_strategy("A", "long", allocation=0.5, qty_price=None, qty_type="money",
                          quantity_expr="if(C > C[1], Equity * 0.2, NaN)"),
                _strategy("B", "short", allocation=0.5, qty_price=None)]
    _strict(build, SEPARATE_BASIS, seed=0)


@pytest.mark.parametrize("basis", [None, "own"])
def test_split_with_strategy_equity(basis):
    options = {**SEPARATE_BASIS, "corporate_action_policy": "raw_with_separate_actions", "adjustment_policy": "raw"}
    def build():
        sts = [_strategy("A", "long", allocation=0.4, qty_price=None, max_positions=4),
               _strategy("B", "short", allocation=0.6, qty_price=None, quantity=0.05, max_positions=4)]
        return _with(sts, allocation_basis={"A": basis} if basis else {})
    _strict(build, options, frame=_split_frame(0))


@pytest.mark.parametrize("basis", [None, "own", "start", "combined"])
@pytest.mark.parametrize("combined", [True, False])
def test_statistics_read_the_strategy_allocation(basis, combined):
    # S.Alloc is the equity statistics' allocation (TWEQ compounds by profit over it; DDPct reads it)
    drawdown = basis != "start"  # [PY] refuses DDPct with a start basis (below)
    def build():
        sts = [_strategy("A", "long", allocation=0.5, qty_price=None, qty_type="money",
                         quantity_expr=_rt("if(S.DDPct > 0.01, 2000, 5000) * S.TWEQ" if drawdown else "5000 * S.TWEQ")),
               _strategy("B", "short", allocation=0.5, qty_price=None, qty_type="money",
                         quantity_expr=_rt("if(S.DDPct > 0.02, 1000, 3000)" if drawdown else "3000 * S.TWEQ"))]
        return _with(sts, allocation_basis={"A": basis, "B": basis} if basis else {})
    _strict(build, {**OPTIONS, "use_combined_equity": combined}, seed=0)


def test_drawdown_with_a_start_basis_stays_a_python_error():
    sts = _with([_strategy("A", "long", allocation=0.5, qty_price=None, qty_type="money",
                           quantity_expr=_rt("if(S.DDPct > 0.01, 2000, 5000)"))], allocation_basis={"A": "start"})
    with pytest.raises(ValueError, match="percentage drawdown with a start allocation basis"):
        run_backtest(sts, _frame(0), 100_000., {**OPTIONS, "core": "rust"})


@pytest.mark.parametrize("basis", [None, "own", "start", "combined"])
@pytest.mark.parametrize("combined", [True, False])
def test_native_compounded_statistics_with_allocation_basis(basis, combined):
    def build():
        sts = [_strategy("A", "long", allocation=0.5, qty_price=None, qty_type="money",
                         quantity_expr=_rt("if(S.DDPct > 0.01, 2000, 5000) * S.TWEQ"), realtest_compounded=True),
               _strategy("B", "short", allocation=0.5, qty_price=None, qty_type="money",
                         quantity_expr=_rt("if(S.DDPct > 0.02, 1000, 3000)"), realtest_compounded=False)]
        return _with(sts, allocation_basis={"A": basis, "B": basis} if basis else {})
    _strict(build, {**OPTIONS, "use_combined_equity": combined}, seed=2, gaps=0.03)


@pytest.mark.parametrize("basis", [None, "own"])
def test_pyramid_adds_size_from_the_strategy_basis(basis):
    def build():
        sts = [_strategy("P", "long", allocation=0.3, qty_price=None, entry_limit=None, entry_time="next_open",
                         entry_setup="C < C[1] and V > 0", exit_rule="bars_held >= 8", allow_pyramid=True,
                         max_pyramid=2, quantity=0.2, commission="if(IsExit, Shares * .01, .5)"),
               _strategy("B", "short", allocation=0.6, qty_price=None, commission="if(IsExit, Shares * .01, .5)")]
        return _with(sts, allocation_basis={"P": basis} if basis else {})
    _strict(build, {**SEPARATE_BASIS, "fee_model": "commission"}, seed=1)


@pytest.mark.parametrize("combined", [True, False])
def test_tracker_with_a_start_basis(combined):
    # [PY] a tracker may carry a start basis (an isolated Benchmark); its analytic capital sizes from it
    def build():
        sts = [_strategy("A", "long", qty_price=None),
               _strategy("T", "short", qty_price=None, is_tracker=True, max_positions=2)]
        return _with(sts, allocation_basis={"T": "start"}, allocation_scale={"T": 0.5})
    _strict(build, {**OPTIONS, "use_combined_equity": combined}, seed=0)


def test_separate_cash_with_account_sizing_is_unchanged():
    # cash ownership is separate from the basis: separate strategy cash sizing from the account still runs (the
    # trades' reported allocation basis is the strategy's own cash plus marks, bit for bit: test_rust_core_fg_exact)
    _strict(_sleeves(), {**OPTIONS, "shared_cash": False}, seed=0, meta=False)


@pytest.mark.parametrize("basis,second_shares", [(None, 21), ("own", 21), ("start", 19), ("combined", 20)])
def test_separate_cash_sizes_from_the_selected_previous_close_basis(basis, second_shares):
    dates = pd.date_range("2024-01-01", periods=8, freq="B")
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    prices = [100.0, 100.0, 110.0, 120.0, 130.2, 130.2, 130.2, 130.2]
    frame = pd.DataFrame({column: prices for column in "OHLC"}, index=index).assign(V=1_000)
    strategies = [AdvancedStrategy(name="A", side="long", allocation=0.5, entry_setup="C == 100 or C > 130",
                                   exit_rule="C == 110", entry_time="next_open", exit_time="next_open",
                                   qty_type="percent", quantity=0.5, qty_round=1, commission="10",
                                   allocation_basis=basis, allocation_scale=0.5 if basis == "combined" else 1.0),
                  AdvancedStrategy(name="B", side="long", allocation=0.5, entry_setup="0", exit_rule="0")]
    options = {**SEPARATE_BASIS, "timeframe": "1d", "shared_cash": False, "allow_negative_free_cash": False}
    for engine in ("rust_only", "python"):
        rows = result_items(run_backtest(strategies, frame, 10_000.0, {**options, "core": engine}))
        row = next(row for row in rows if row["strategy_name"] == "A")
        if engine == "rust_only":
            assert row["core_path"] == "rust"
        assert [trade["shares"] for trade in row["trades"]] == [25, second_shares]
        assert row["trades"][1]["entry_date"] == 5
        assert row["equity_curve"][3] == pytest.approx(5480.0)


@pytest.mark.parametrize("over,reason", [
    (dict(qty_price="order_price"), "QtyPrice: OrderPrice with strategy equity sizing"),
    (dict(skip="OrderSum(Side * FillFraction) > 0.5"), "OrderSum with strategy equity sizing"),
    (dict(options={"stats_groups": {"G": {"strategies": ["A", "B"], "max_gross_exposure": 0.5}}}),
     "StatsGroup exposure caps with strategy equity sizing"),
])
def test_other_strategy_equity_forms_keep_named_refusals(over, reason):
    def build():
        sts = [_strategy("A", "long", allocation=0.4, qty_price=over.get("qty_price"),
                         **({"setup_skip": over["skip"]} if "skip" in over else {})),
               _strategy("B", "short", allocation=0.6, qty_price=None)]
        return _with(sts, allocation_basis={"A": over["basis"]} if "basis" in over else {})
    options = {**SEPARATE_BASIS, **over.get("options", {}), "core": "rust_only"}
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(build(), _frame(0), 100_000., options)


def test_python_refusals_of_allocation_basis_stay_python_errors():
    # driver.py raises for an allocation basis with QtyPrice: OrderPrice; the Rust request falls back and raises it
    sts = _with([_strategy("A", "long", allocation=0.4)], allocation_basis={"A": "own"})
    with pytest.raises(ValueError, match="allocation_basis is not supported with QtyPrice: OrderPrice"):
        run_backtest(sts, _frame(0), 100_000., {**OPTIONS, "core": "rust"})


# ------------------------------------------------------------------------------------------ E1b: effective capital

CAPITAL = [{"capital_factor": 0.5}, {"capital_factor": 1.5}, {"fixed_sizing_capital": 60_000.0},
           {"fixed_sizing_capital": 90_000.0}]
_CAPITAL_IDS = ["factor.5", "factor1.5", "fixed60k", "fixed90k"]


@pytest.mark.parametrize("capital", CAPITAL, ids=_CAPITAL_IDS)
@pytest.mark.parametrize("build", [_sleeves(), _sleeves(entry_limit=None, entry_time="next_open"), _daily_resting],
                         ids=["limit", "market", "daily"])
def test_capital_sizing_scales_the_sizing_equity(build, capital):
    _strict(build, {**OPTIONS, **capital}, seed=0)


@pytest.mark.parametrize("capital", CAPITAL, ids=_CAPITAL_IDS)
@pytest.mark.parametrize("combined", [True, False])
def test_capital_sizing_of_strategy_equity_and_trackers(capital, combined):
    # [PY] _eff_cap_strat: a factor scales each strategy's own equity; a fixed capital is shared by their bases, the
    # real strategies among themselves and a tracker its share of the whole total
    def build():
        return [_strategy("A", "long", allocation=0.3, qty_price=None),
                _strategy("B", "short", allocation=0.7, qty_price=None, quantity=0.05, max_positions=2),
                _strategy("T", "long", qty_price=None, is_tracker=True, entry_limit=None, entry_time="next_open")]
    _strict(build, {**OPTIONS, **capital, "use_combined_equity": combined}, seed=1)


@pytest.mark.parametrize("leverage", [None, 1.5])
@pytest.mark.parametrize("capital", CAPITAL, ids=_CAPITAL_IDS)
@pytest.mark.parametrize("seed", [0, 2])
def test_capital_sizing_budget_clips_long_entries(capital, leverage, seed):
    # without negative free cash the long budget is the open equity's sizing capital (times the leverage) less the
    # committed longs, in place of the cash clip ([PY] _active_entry_budget)
    # small commissions: the account stays positive (a nonpositive one runs on Python, below)
    cost = "0.0002 * FillValue"
    def build():
        return [_strategy("A", "long", qty_price=None, quantity=0.4, max_positions=4, max_per_turn=2, commission=cost),
                _strategy("M", "long", qty_price=None, entry_limit=None, entry_time="next_open", quantity=0.3,
                          max_positions=3, commission=cost),
                _strategy("D", "long", qty_price=None, decision_timeframe="1d", entry_setup="C < C[1] and V > 0",
                          entry_limit="C - 0.01 * C", exit_rule="bars_held >= 2", quantity=0.3, max_positions=3,
                          max_per_turn=99, commission=cost)]
    options = {**OPTIONS, **capital, "allow_negative_free_cash": False}
    if leverage:
        options.update(enable_leverage=True, max_leverage=leverage)
    _strict(build, options, seed=seed, gaps=0.03 if seed == 2 else 0.0)


@pytest.mark.parametrize("capital", CAPITAL[:3], ids=_CAPITAL_IDS[:3])
def test_capital_sizing_with_account_caps_and_exposure_reads(capital):
    # the decision equity the caps and NetExp divide by is its sizing capital ([PY] _decision_cap_equity)
    def build():
        return [_strategy("A", "long", qty_price=None, quantity=0.3, max_positions=4,
                          entry_skip="NetExp > 0.5"),
                _strategy("B", "short", qty_price=None, quantity=0.2, max_positions=3)]
    _strict(build, {**OPTIONS, **capital, "max_gross_exposure": 0.8, "max_long_net_exposure": 0.6,
                    "exposure_mode": "weight"}, seed=0)


@pytest.mark.parametrize("capital", CAPITAL[:3], ids=_CAPITAL_IDS[:3])
def test_capital_sizing_with_statsgroup_and_symbol_caps(capital):
    def build():
        return [_strategy("A", "long", qty_price=None, quantity=0.3, max_positions=4, max_per_turn=2),
                _strategy("B", "short", qty_price=None, quantity=0.2, max_positions=3)]
    options = {**OPTIONS, **capital, "max_symbol_exposure": 0.25,
               "stats_groups": {"G": {"strategies": ["A", "B"], "max_gross_exposure": 0.7,
                                      "max_net_exposure": 0.4}}}
    _strict(build, options, seed=2, gaps=0.03)


@pytest.mark.parametrize("capital", CAPITAL[1:3], ids=_CAPITAL_IDS[1:3])
def test_capital_sizing_with_statistics_and_the_sequential_selector(capital):
    def build():
        return [_strategy("A", "long", qty_price=None, quantity_expr=_rt("0.2 * S.TWEQ"), entry_limit=None,
                          entry_time="next_open", commission="0.0002 * FillValue", max_per_turn=None),
                _strategy("B", "long", qty_price=None, entry_limit=None, entry_time="next_open", quantity=0.2,
                          commission="0.0002 * FillValue", max_per_turn=None)]
    _strict(build, {**OPTIONS, **capital, "allow_negative_free_cash": False}, seed=1)
    _strict(build, {**OPTIONS, **capital, "selector_mode": "sequential", "allocator_mode": "sequential",
                    "rt_selection_mode": "default", "allow_negative_free_cash": False}, seed=1)


def test_capital_sizing_with_nonpositive_equity_runs_on_rust():
    # [PY] blocks new exposure and warns while the equity is not positive; the core does the same (543 row 66d)
    def build():
        return [_strategy("S", "short", qty_price=None, qty_type="money", quantity_expr="Equity * 40",
                          max_positions=6, max_per_turn=3)]
    options = {**OPTIONS, "capital_factor": 2.0}
    reference = result_items(run_backtest(build(), _frame(0), 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), _frame(0), 100_000., {**options, "core": "rust"}))
    assert min(reference[0]["equity_curve"]) <= 0.0
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    assert compare_results(reference, candidate, kind="case").passed


@pytest.mark.parametrize("over,reason", [
    (dict(options={"shared_cash": False}), "capital sizing with separate strategy cash"),
    (dict(fields={"allow_pyramid": True, "max_pyramid": 2}), "pyramiding with capital sizing"),
    (dict(basis="start"), "allocation_basis with capital sizing is refused by the Python engine"),
])
def test_other_capital_sizing_forms_keep_named_refusals(over, reason):
    sts = _with([_strategy("A", "long", **{"qty_price": None, **over.get("fields", {})})],
                allocation_basis={"A": over["basis"]} if "basis" in over else {})
    options = {**OPTIONS, "capital_factor": 0.5, **over.get("options", {}), "core": "rust_only"}
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(sts, _frame(0), 100_000., options)
