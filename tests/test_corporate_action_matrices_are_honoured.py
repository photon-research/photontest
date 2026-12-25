"""A0 / spec 19.2: the names `build_action_matrices` emits must be the names the engine honours.

`corporate_actions.build_action_matrices` produces `dividend` (singular) and `split_ratio`, and
enrichment and cache conversion preserve those names. The driver recognised only `dividends`,
`Dividends` and `DIV` for cash, and took splits solely from `options["split_matrix"]`.

So a frame enriched with real corporate actions produced matrices that expressions could read
while the cash was never credited and the split never applied -- silently, on any unadjusted-data
run holding through an ex-date. Nothing raised; the equity curve was simply wrong.

These pin the *equivalence*: the emitted name must behave exactly like the alias that already
worked. Comparing spellings is what makes the assertion meaningful — a test that merely ran a
dividend and checked equity was non-zero would have passed before the fix.

Uses the low-level `compile_portfolio` + `run_simulation` path, and the matrix/strategy helpers
from `test_engine_feature_phases`, because that is where the existing dividend coverage lives and
duplicating those builders would be a second thing to keep in sync.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from tests.test_engine_feature_phases import _simple_mats, _simple_strategy

CAPITAL = 100_000.0
SHARES = 10.0


def _final_equity(action_key: str | None, amount: float = 1.0) -> float:
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    if action_key is not None:
        div = np.zeros((d, n), dtype=np.float64)
        div[2, 0] = amount
        mats[action_key] = div

    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=CAPITAL
    )
    state = run_simulation(
        portfolio,
        options={
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
            "corporate_action_policy": "separate_actions",
        },
    )
    return float(state.equity_curves[-1, 0])


def test_the_emitted_singular_name_credits_the_same_cash_as_the_plural_alias() -> None:
    """The defect in its plainest form.

    `dividends` was honoured and `dividend` -- the name the corporate-action pipeline actually
    produces -- was not, so the cash silently vanished.
    """
    plural = _final_equity("dividends")
    singular = _final_equity("dividend")

    assert singular == pytest.approx(plural, rel=1e-9), (
        "the singular name build_action_matrices emits credits different cash than the plural "
        "alias, so a corporate-action-enriched frame loses the dividend"
    )


def test_a_dividend_actually_moves_equity() -> None:
    """Guards the guard: if dividends credited nothing, the equivalence holds trivially at zero."""
    without = _final_equity(None)
    with_div = _final_equity("dividend")

    assert with_div == pytest.approx(without + SHARES * 1.0, rel=1e-9), (
        "a 1.00 per-share dividend on 10 held shares did not add 10.00 of cash, so the "
        "equivalence test above proves nothing"
    )


def test_a_div_like_loader_column_is_not_a_cashflow_without_a_source_contract() -> None:
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.asarray([[True], [False], [False], [False], [False]])
    mats["DIV"] = np.asarray([[0.0], [0.0], [1.0], [0.0], [0.0]])
    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=CAPITAL
    )
    state = run_simulation(portfolio, options={"slippage_bps": 0.0, "fee_bps": 0.0})

    assert float(state.equity_curves[-1, 0]) == pytest.approx(_final_equity(None))


def test_adjusted_prices_refuse_separate_corporate_actions() -> None:
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.asarray([[True], [False], [False], [False], [False]])
    mats["dividend"] = np.asarray([[0.0], [0.0], [1.0], [0.0], [0.0]])
    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=CAPITAL
    )
    with pytest.raises(ValueError, match="already includes dividends"):
        run_simulation(
            portfolio,
            options={
                "corporate_action_policy": "separate_actions",
                "adjustment_policy": "adjusted_no_separate_actions",
            },
        )


def test_split_adjusted_prices_can_still_receive_separate_cash_dividends() -> None:
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.asarray([[True], [False], [False], [False], [False]])
    mats["dividend"] = np.asarray([[0.0], [0.0], [1.0], [0.0], [0.0]])
    mats["split_ratio"] = np.ones((d, n), dtype=np.float64)
    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=CAPITAL
    )
    state = run_simulation(
        portfolio,
        options={
            "corporate_action_policy": "separate_actions",
            "adjustment_policy": "split_adjusted",
        },
    )
    assert float(state.equity_curves[-1, 0]) == pytest.approx(CAPITAL + SHARES)


def test_split_adjusted_prices_refuse_a_second_split_adjustment() -> None:
    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    mats["entry"] = np.asarray([[True], [False], [False], [False], [False]])
    mats["split_ratio"] = np.asarray([[1.0], [1.0], [2.0], [1.0], [1.0]])
    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = compile_portfolio(
        [strategy], mats, options={"use_prev_bar_for_entries": False}, initial_capital=CAPITAL
    )
    with pytest.raises(ValueError, match="already includes splits"):
        run_simulation(
            portfolio,
            options={
                "corporate_action_policy": "separate_actions",
                "adjustment_policy": "split_adjusted",
            },
        )


def _final_state(split_key: str | None, ratio: float = 2.0):
    """Run five bars holding through a bar-2 split delivered via the given channel."""
    from photontest.engine.compiler import compile_portfolio as _compile
    from photontest.engine.driver import run_simulation as _run

    d, n = 5, 1
    mats = _simple_mats(d, n, price=100.0)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats["entry"] = entry
    options = {
        "use_prev_bar_for_entries": False,
        "corporate_action_policy": "separate_actions",
    }
    if split_key == "split_ratio":
        split = np.ones((d, n), dtype=np.float64)
        split[2, 0] = ratio
        mats["split_ratio"] = split
    elif split_key == "split_matrix":
        split = np.ones((d, n), dtype=np.float64)
        split[2, 0] = ratio
        options["split_matrix"] = split

    strategy = _simple_strategy(exit_rule="bars_held >= 4", qty=SHARES)
    portfolio = _compile([strategy], mats, options=options, initial_capital=CAPITAL)
    state = _run(portfolio, options={"slippage_bps": 0.0, "fee_bps": 0.0, **options})
    return state


def test_the_emitted_split_ratio_matrix_is_actually_applied() -> None:
    """Audit F-09: the dividend half had a direct regression test and the split half did not,
    so "dividend cash and splits verified" was a stronger claim than the committed evidence.

    A 2:1 split at constant prices must double the held share count against the no-split run —
    and it must behave identically whether delivered as the `split_ratio` matrix the
    corporate-action pipeline emits or as the explicit `options["split_matrix"]` channel that
    always worked.
    """
    baseline = float(_final_state(None).equity_curves[-1, 0])
    via_matrix = float(_final_state("split_ratio").equity_curves[-1, 0])
    via_option = float(_final_state("split_matrix").equity_curves[-1, 0])

    # Price is flat at 100, so doubling 10 held shares at bar 2 realises +1000 at the bar-4
    # exit. If the split were ignored, via_matrix would equal the baseline exactly — which is
    # precisely what happened before the driver honoured the emitted name.
    assert via_matrix == pytest.approx(baseline + SHARES * 100.0, rel=1e-9), (
        "the split_ratio matrix the corporate-action pipeline emits did not double the held "
        "shares on a 2:1 split"
    )
    assert via_matrix == pytest.approx(via_option, rel=1e-9), (
        "split_ratio matrix and explicit split_matrix option applied different splits for "
        "the same 2:1 event"
    )


@pytest.mark.parametrize("bar_core", ["off"])
def test_supplied_zero_dividend_shape_is_still_validated(bar_core):
    mats = _simple_mats(5, 1)
    mats["entry"] = np.zeros((5, 1), np.bool_)
    mats["dividend"] = np.zeros((4, 1), np.float64)
    portfolio = compile_portfolio([_simple_strategy()], mats, options={}, initial_capital=CAPITAL)
    with pytest.raises(ValueError, match="dividend matrix shape"):
        run_simulation(portfolio, options={"bar_core": bar_core,
                                           "corporate_action_policy": "separate_actions"})
