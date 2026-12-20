"""543 audit row 46.5 and row 65: target mode (DynamicSizing) shapes Python runs, on the Rust core exactly as on
Python; the shapes that stay refused keep a named refusal."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.engine.run import run_backtest
from tests.rust_core_reference import python_carry_reference  # noqa: F401 (records Python's carry flows)
from photontest.engine.rust.compare import compare_results
from tests.test_rust_core_target import (BASE, _assert_refused, _assert_strict, _orders, _panel, _python, _rows, _rust,
                                         _target, _warnings)

pytest.importorskip("photon_rust_core")

SHORTS = [_target("t0", "If(C > C[3], 20, -15)"), _target("t1", "If(C > C[1], 0.2, -0.1)", "weight")]
MIXED = [_orders("o0"), _target("t0", "If(C > C[3], 20, -15)")]


def _dividends(frame):
    out = frame.assign(dividend=0.0)
    for row in (20, 34, 47):
        out.iloc[row * 3 + 1, out.columns.get_loc("dividend")] = 0.4
    return out


def _same(reference, candidate, key):
    assert [row.get(key) for row in _rows(reference)] == [row.get(key) for row in _rows(candidate)]


# account_ledger_audit and include_pnl_attribution: a target fill posts its principal, fee and realized P&L events
# and splits its income by leg ([PY] _record_target_fill_accounting); a target slot's dividend, interest and closing
# mark count on its own side ([PY] _effective_side).
@pytest.mark.parametrize("book", ["targets", "mixed"])
@pytest.mark.parametrize("option", ["account_ledger_audit", "include_pnl_attribution"])
def test_ledger_and_pnl_attribution_with_target_sleeves(option, book):
    strategies = SHORTS if book == "targets" else MIXED
    options = {**BASE, option: True, "corporate_action_policy": "separate_actions",
               "accrue_financing_interest": True, "long_financing_rate_annual": 0.05, "short_borrow_rate_annual": 0.2}
    reference, candidate = _assert_strict(strategies, _dividends(_panel()), 100_000.0, options)
    key = "account_summary" if option == "account_ledger_audit" else "pnl_attribution"
    assert any(row.get(key) for row in _rows(reference))
    _same(reference, candidate, key)


def test_track_excursions_beside_target_sleeves():
    _assert_strict(MIXED, _panel(), 100_000.0, {**BASE, "track_excursions": True})


def _renamed(result):
    rows = [dict(row) for row in _rows(result)]
    for position, row in enumerate(rows):
        if row.get("strategy_name") == "t0":
            row["strategy_name"] = f"t0#{position}"
    return rows


def test_duplicate_strategy_names_beside_a_target_sleeve():
    # [PY] the loop runs an ordinary sleeve and a target sleeve of one name (the bar core refuses them); the
    # comparison tool keys rows by name, so they are compared by position
    strategies = [_orders("t0"), _target("t0")]
    reference = _python(strategies, _panel(), 100_000.0, BASE)
    candidate = _rust(strategies, _panel(), 100_000.0, BASE)
    assert all(row.get("core_path") == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    report = compare_results(_renamed(reference), _renamed(candidate), kind="case", exact=True)
    assert report.passed, report.text()
    assert _warnings(reference) == _warnings(candidate)


def test_target_price_round_formula():
    target = _target("t0", price_round="If(C > 50, 0.05, 0.01)")
    _assert_strict([target], _panel(), 100_000.0, {**BASE, "slippage_bps": 7.0})


@pytest.mark.parametrize("qty_price", ["fill_price", "order_price"])
def test_target_ignores_qty_price(qty_price):
    _assert_strict([_target("t0", qty_price=qty_price)], _panel(), 100_000.0, BASE)


@pytest.mark.parametrize("run", [_python, _rust])
def test_target_policy_unknown_keys_raise_as_python(run):
    # [PY] options validation refuses an unknown target_policy key on both cores (not a Rust gap)
    with pytest.raises(ValueError, match="target_policy"):
        run([_target("t0")], _panel(), 100_000.0, {**BASE, "target_policy": {"min_trade_value": 500.0, "note": 1}})


@pytest.mark.parametrize("commission,slippage", [("0.001 * Shares * FillPrice + 1", None),
                                                 ("rt_max(1, 0.0005 * Shares * FillPrice)", "0.0003 * FillPrice + 0.01"),
                                                 (None, "0.02")])
def test_target_fill_cost_formulas(commission, slippage):
    target = _target("t0")
    target.commission = commission
    target.slippage = slippage
    _assert_strict([target], _panel(bars=50), 100_000.0, {**BASE, "commission_fixed": 0.0})


def test_target_cost_formula_reading_bar_data_stays_refused():
    target = _target("t0")
    target.commission = "0.001 * Shares * C"
    _assert_refused([target], _panel(bars=50), 100_000.0, BASE, "target mode: t0: commission")


# R2.14: a supplied is_in_universe column is a target's eligibility at its decision row, beside a close there (the
# weight-books sound rule: [PY] reads the column alone, the float matrix cast to bool, so a member row without prices
# can open there; KNOWN_BUGS Target-Universe-No-Close-1).
def _universe_frame():
    frame = _panel()
    dates = frame.index.get_level_values("date").unique()
    frame.loc[(dates[25], "BBB"), ["O", "H", "L", "C"]] = np.nan
    frame["tq"] = 12.0
    frame.loc[frame.index.get_level_values("date") >= dates[25], "tq"] = 25.0
    frame = frame.drop(index=(dates[40], "CCC"))
    return frame


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_universe_column_is_target_eligibility(timing):
    frame = _universe_frame()
    options = {**BASE, "rt_source_lifecycle": True}
    strategies = [_target("t0", "tq", timing=timing)]
    plain, _ = _assert_strict(strategies, frame, 100_000.0, options)
    member = frame.assign(is_in_universe=True)
    rust = _rust(strategies, member, 100_000.0, options)
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    # a column of members everywhere changes nothing on Rust: a decision also needs a close on its decision row
    np.testing.assert_array_equal(np.asarray(_rows(rust)[0]["equity_curve"], dtype=float),
                                  np.asarray(_rows(plain)[0]["equity_curve"], dtype=float))
    if timing == "next_open":
        # [PY] admits BBB's trade decided on its missing close (KNOWN_BUGS Target-Universe-No-Close-1)
        python = _python(strategies, member, 100_000.0, options)
        assert list(_rows(python)[0]["equity_curve"]) != list(_rows(plain)[0]["equity_curve"])


def test_universe_column_leaving_the_universe():
    # Membership transitions (False cells): the target universe gates are ported (weight-books stage 1b-B: outside
    # the universe a target reduces or closes but never opens or adds), so a target-only book runs on Rust as on
    # Python; beside an ordinary strategy the column stays refused by name
    frame = _panel()
    dates = frame.index.get_level_values("date").unique()
    frame["tq"] = 12.0
    frame.loc[frame.index.get_level_values("date") >= dates[25], "tq"] = 25.0
    frame["is_in_universe"] = True
    frame.loc[frame.index.get_level_values("date") >= dates[30], "is_in_universe"] = False
    _assert_strict([_target("t0", "tq")], frame, 100_000.0, BASE)
    _assert_refused([_orders("o0"), _target("t0", "tq")], frame, 100_000.0, BASE, "universe membership column")


# Shapes that stay refused by name (see the report): StrategyScore formulas (a target tracker runs since weight-books
# stage 1b-B: tests/test_rust_core_target.py test_target_tracker_beside_a_real_owner).
REFUSED = {
    "strategy_score": ([_target("t0", strategy_score="C / 100"), _target("t1", "If(C > C[1], 10, 5)")], {},
                       "runtime StrategyScore"),
}


@pytest.mark.parametrize("shape", sorted(REFUSED))
def test_target_shapes_that_stay_refused(shape):
    strategies, options, text = REFUSED[shape]
    _assert_refused(strategies, _panel(), 100_000.0, {**BASE, **options}, text)


# Row 65 (R3.6): a target slot's delisting at a declared price settles at that price directly (no slippage, zero
# allowed), less the strategy's commission on the payout. Python ignores delist_price (KNOWN_BUGS Delist-Price-1):
# hand values.
def _delist_frame():
    rows = [(d, "ABC", c) for d, c in [("2024-01-05", 20), ("2024-01-08", 20), ("2024-01-09", 21), ("2024-01-10", 19)]]
    rows += [(d, "MKT", 100) for d in ["2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
                                       "2024-01-12"]]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "C"]).assign(date=lambda f: pd.to_datetime(f["date"]))
    frame = frame.assign(O=frame["C"], H=frame["C"], L=frame["C"], V=10_000)
    return frame.set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("price", [0.0, 3.0])
def test_target_delisting_settles_at_its_price(price):
    facts = {"ABC": {"delist_date": "2024-01-11", "delist_price": price}}
    options = {**BASE, "core": "rust_only", "instrument_metadata_by_symbol": facts, "slippage_model": "fixed",
               "slippage_model_bps": 50.0}
    result = pt.run_backtest_advanced_fast(_target("t0", "100", symbols=["ABC"]), _delist_frame(),
                                           initial_capital=100_000, options=options)
    assert result["core_path"] == "rust"
    # bought 100 at 20 plus 50 bps fixed slippage (20.1) and $1, paid out 100 x price less $1
    assert result["final_equity"] == pytest.approx(100_000 - 100 * 20.1 - 1.0 + 100 * price - 1.0, abs=1e-9)
    fills = result["target"]["fills"]
    last = fills[-1]
    assert str(result["bar_dates"][last["bar_index"]].date()) == "2024-01-11"
    assert last["execution_price"] == price and last["commission"] == 1.0


def test_funding_without_a_rate_raises_python_error_without_a_python_run():
    frame = _panel(symbols=("AAA",), bars=10)
    strategy = _orders("o0")
    options = {**BASE, "accrue_funding": True, "market": "crypto_linear_perp"}
    # rust_only never runs Python: the error is the Rust glue's own
    with pytest.raises(ValueError, match="^accrue_funding=True requires a 'funding_rate' matrix"):
        run_backtest([strategy], frame, 100_000.0, {**options, "core": "rust_only"})
    with pytest.raises(ValueError, match="^accrue_funding=True requires a 'funding_rate' matrix"):
        _python([strategy], frame, 100_000.0, options)


# Separate strategy cash: [PY] drops leverage there with a warning (cash sizing), and a target formula's Cash is the
# strategy's own bucket at the decision's book (the previous close's for NextOpen, the live close for ThisClose).
def test_leverage_with_separate_strategy_cash():
    strategies = [_target("t0", "0.6", "weight"), _target("t1", "If(C > C[1], 0.5, 0.2)", "weight")]
    options = {**BASE, "enable_leverage": True, "max_leverage": 2.0, "shared_cash": False}
    _assert_strict(strategies, _panel(), 100_000.0, options)


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_target_cash_read_with_separate_strategy_cash(timing):
    strategies = [_target("t0", "Cash / C / 20", timing=timing),
                  _target("t1", "If(S.Cash > 30000, 30, 10)", timing=timing)]
    _assert_strict(strategies, _panel(), 100_000.0, {**BASE, "shared_cash": False})


def test_ordinary_pyramiding_beside_a_target_sleeve():
    pyramid = _orders("o0", entry_setup="C > C[1]", exit_rule="BarsHeld >= 6", allow_pyramid=True, max_pyramid=3)
    _assert_strict([pyramid, _target("t0")], _panel(), 100_000.0, BASE)


def test_ordinary_category_cap_beside_a_target_sleeve():
    ordinary = _orders("o0", category="If(C > 50, 1, 2)", max_same_cat=1)
    _assert_strict([ordinary, _target("t0")], _panel(), 100_000.0, BASE)


def test_ordinary_symbol_side_count_beside_short_target_slots():
    # Combined(PositionSum(Side < 0, Symbol)) counts a short target slot on its own side ([PY] _effective_side)
    ordinary = _orders("o0", setup_skip="Combined(PositionSum(Side < 0, Symbol)) > 0")
    _assert_strict([ordinary, _target("t0", "If(C > C[3], 20, -15)")], _panel(), 100_000.0,
                   {**BASE, "selector_mode": "realtest", "allocator_mode": "realtest"})


@pytest.mark.parametrize("interest", [
    {"account_interest_model": "balances_v1", "cash_interest_rate_annual": 0.05},
    {"accrue_financing_interest": True, "long_financing_rate_annual": 0.05, "short_borrow_rate_annual": 0.20},
])
def test_target_account_interest_with_futures_cash(interest):
    metadata = {symbol: {"asset_class": "future", "point_value": 5.0, "price_currency": "USD"}
                for symbol in ("AAA", "BBB", "CCC")}
    options = {**BASE, **interest, "instrument_metadata_by_symbol": metadata,
               "realtest_data_bindings": {"economics": True}}
    _assert_strict([_target("t0", "If(C > C[3], 20, -15)")], _panel(), 100_000.0, options)


@pytest.mark.parametrize("read", ["Extern(@t0, Shares)", "Extern(@t0, C)"])
def test_library_extern_on_a_target_strategy(read):
    options = {**BASE, "selector_mode": "realtest", "allocator_mode": "realtest", "library": {"Foo": read}}
    strategies = [_orders("o0", quantity_expr="10 + If(Foo > 0, 5, 0)"),
                  _target("t0", "If(C > C[2], 60, -60)")]
    _assert_strict(strategies, _panel(), 100_000.0, options)
