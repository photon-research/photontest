"""Exposure uses the end-of-bar book, including positions without an exit."""
import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.metrics import MetricsCalculator


def _run_book(*, liquidate=False, bar_core="off", point_value=1.0):
    prices = np.array([[100.], [110.], [120.], [130.]])
    entry = np.array([[True], [False], [False], [False]])
    matrices = {key: prices.copy() for key in ("O", "H", "L", "C")}
    matrices.update(entry=entry, is_in_universe=np.ones_like(entry))

    class Long:
        name = "long"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.
        entry_setup = "entry"; setup_score = "1"; exit_rule = "0"
        entry_limit = None; entry_stop = None

    class Short(Long):
        name = "short"; side = "short"

    options = {"use_prev_bar_for_entries": False, "liquidate_on_end": liquidate,
               "bar_core": bar_core, "allow_opposite_same_sym": True,
               "allow_multi_strategy_same_symbol": True,
               "point_value": point_value}
    portfolio = compile_portfolio([Long(), Short()], matrices, options=options,
                                  initial_capital=1000.)
    state = run_simulation(portfolio, selector_mode="realtest", options=options)
    return state, build_results(state, portfolio)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("liquidate", [False, True])
def test_open_and_closed_positions_use_the_same_close_book(bar_core, liquidate):
    state, rows = _run_book(liquidate=liquidate, bar_core=bar_core)
    if bar_core == "auto":
        assert state.core_path == "core"
    expected = np.array([100., 110., 120., 0. if liquidate else 130.])
    for row in rows[:2]:
        # both size from the account, which stays at 1000 as the long and the short offset each other
        np.testing.assert_allclose(row["gross_exposure_frac"], expected / 1000.)
        assert MetricsCalculator(row).calculate_all()["AvgExp"] > 0
    account = rows[-1]
    np.testing.assert_allclose(account["gross_exposure_frac"], 2 * expected / 1000.)
    np.testing.assert_allclose(account["net_exposure_frac"], 0.)
    assert len(account["trades"]) == (2 if liquidate else 0)


def test_loop_core_exposure_and_economics_are_identical():
    _, loop = _run_book(bar_core="off")
    _, core = _run_book(bar_core="auto")
    for a, b in zip(loop, core):
        for key in ("gross_exposure_frac", "net_exposure_frac", "equity_curve", "trades"):
            assert a[key] == b[key]


def test_single_bar_still_has_book_exposure():
    metrics = MetricsCalculator({"equity_curve": [1000.], "initial_capital": 1000.,
                                 "gross_exposure_frac": [0.5], "trades": []}).calculate_all()
    assert metrics["AvgExp"] == metrics["MaxExp"] == 50.
