"""F and G: the last-bit sum orders of separate strategy cash and of carry cash flows, exactly against Python
(ENGINE_PARITY_PLAN.md Progress, F and G).

F: [PY] driver.py posts a fill's principal and its commission to cash (and to separate strategy cash) as two adds,
and a separate-cash strategy's equity is its cash plus np.nansum of its marks (_strategy_equity_at_prices).
G: the engine posts carry to cash once per bar and owner (an interest transition's compensated cash_delta, a
strategy's funding or position financing as a plain sum over its symbols); rust_core_reference totals those posts."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.test_rust_core_slice import OPTIONS, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

SEPARATE = {**OPTIONS, "shared_cash": False}
CARRY = ("interest_cash_flow", "funding_cash_flow", "account_interest_curve")


def _exact(build, options, frame):
    reference = result_items(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    for left, right in zip(reference, candidate):
        for key in ("equity_curve", "equity_curve_alloc", "equity_curve_alloc_net", *CARRY):
            assert (key in left) == (key in right), key
            if key in left:
                assert np.array_equal(np.asarray(left[key], dtype=float), np.asarray(right[key], dtype=float)), key
        assert [(t["allocation_basis"], t.get("fraction"), t["shares"]) for t in left["trades"]] == [
            (t["allocation_basis"], t.get("fraction"), t["shares"]) for t in right["trades"]]
    assert any(row["trades"] for row in reference)
    return reference, candidate


def _carry_frame(seed, dividends=False, funding=False):
    frame = _frame(seed).copy()
    rng = np.random.default_rng(100 + seed)
    if dividends:
        frame["dividend"] = np.where(rng.random(len(frame)) < 0.05, rng.uniform(0.01, 0.3, len(frame)), 0.0)
    if funding:
        frame["funding_rate"] = rng.normal(0.0, 2e-4, len(frame))
    frame.attrs.update(_frame(seed).attrs)
    return frame


def _three_sleeves(**over):
    return lambda: [_strategy("A", "long", allocation=0.3, qty_price=None, max_positions=4, **over),
                    _strategy("B", "short", allocation=0.3, qty_price=None, quantity=0.05, max_positions=3, **over),
                    _strategy("C", "long", allocation=0.4, qty_price=None, quantity=0.2, max_positions=5,
                              entry_limit=None, entry_time="next_open", **over)]


# ------------------------------------------------------------------------------- F: separate strategy cash

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_several_separate_cash_sleeves_are_exact(seed):
    _exact(_three_sleeves(), SEPARATE, _frame(seed))


def test_negative_sleeve_cash_is_exact():
    # B spends far more than its 5% sleeve: its own cash goes below zero while its positions are open
    def build():
        return [_strategy("A", "long", allocation=0.6, qty_price=None),
                _strategy("B", "short", allocation=0.05, qty_price=None, quantity=0.5, max_positions=6,
                          max_per_turn=3)]
    reference, _ = _exact(build, SEPARATE, _frame(0))
    trades = reference[1]["trades"]
    opened = max(sum(t["shares"] * t["entry_price"] for t in trades
                     if t["entry_date"] <= day < t["exit_date"]) for day in {t["entry_date"] for t in trades})
    assert opened > 5_000.  # more than B's whole sleeve is out of its cash


@pytest.mark.parametrize("shared", [True, False])
def test_fees_dividends_and_interest_on_one_bar_are_exact(shared):
    # every fill pays a commission, held positions take dividends, and balance and borrow interest post each bar
    options = {**OPTIONS, "shared_cash": shared, "corporate_action_policy": "raw_with_separate_actions",
               "adjustment_policy": "raw", "account_interest_model": "balances_v1", "cash_interest_rate_annual": .03,
               "short_borrow_interest_rate_annual": .02, "short_proceeds_interest_rate_annual": .01}
    reference, _ = _exact(_three_sleeves(), options, _carry_frame(0, dividends=True))
    assert any(t.get("dividends") for row in reference for t in row["trades"])
    interest = {row["strategy_name"]: row["interest_cash_flow"] for row in reference}
    assert all(interest[name] != 0 for name in (["PORTFOLIO"] if shared else ["A", "B"]))


@pytest.mark.parametrize("shared", [True, False])
def test_pyramid_adds_post_principal_then_commission(shared):
    def build():
        return [_strategy("P", "long", allocation=0.5, qty_price=None, entry_limit=None, entry_time="next_open",
                          entry_setup="C < C[1] and V > 0", exit_rule="bars_held >= 8", allow_pyramid=True,
                          max_pyramid=3, quantity=0.1),
                _strategy("B", "short", allocation=0.5, qty_price=None)]
    _exact(build, {**OPTIONS, "shared_cash": shared}, _frame(1))


# ------------------------------------------------------------------------------------ G: carry sum order

@pytest.mark.parametrize("shared", [True, False])
def test_financing_and_funding_on_several_positions_per_bar_are_exact(shared):
    options = {**OPTIONS, "shared_cash": shared, "accrue_funding": True, "accrue_financing_interest": True,
               "financing_periods_per_year": 252 * 24, "long_financing_rate_annual": .07,
               "short_borrow_rate_annual": .05}
    reference, _ = _exact(_three_sleeves(), options, _carry_frame(1, funding=True))
    rows = [row for row in reference if row["strategy_name"] in "ABC"]
    assert all(row["interest_cash_flow"] != 0 and row["funding_cash_flow"] != 0 for row in rows)


@pytest.mark.parametrize("shared", [True, False])
def test_balance_interest_components_per_bar_are_exact(shared):
    options = {**OPTIONS, "shared_cash": shared, "account_interest_model": "balances_v1",
               "cash_interest_rate_annual": .04, "short_borrow_interest_rate_annual": .03,
               "short_proceeds_interest_rate_annual": .02}
    reference, _ = _exact(_three_sleeves(), options, _frame(2))
    assert any(row["interest_cash_flow"] != 0 for row in reference)
