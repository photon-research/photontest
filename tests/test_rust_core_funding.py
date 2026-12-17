"""Per-trade funding attribution runs on Rust, zero or not (C38 lifted, R29)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.rust_core_reference import python_carry_reference  # noqa: F401


pytest.importorskip("photon_rust_core")

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest",
               fee_model="commission", bar_core="off", liquidate_on_end=True,
               qty_round_step=0, accrue_funding=True, attribute_funding_per_trade=True)


def _frame(rate=0.0, *, matrix=True):
    dates = pd.bdate_range("2024-01-02", periods=7)
    closes = np.arange(100., 107.)
    frame = pd.DataFrame(dict(O=np.r_[100., closes[:-1]], H=closes + 2.,
                              L=closes - 2., C=closes, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))
    if matrix:
        frame["funding_rate"] = rate
    return frame


def _strategies(side="long", lifecycle="simple"):
    return [AdvancedStrategy(name="F", side=side,
        entry_setup="BarNum <= 3" if lifecycle == "pyramid" else "BarNum == 1",
        entry_time="next_open", exit_rule="BarsHeld >= 3", exit_time="this_close",
        exit_qty="if(ExitNum == 0, 0.5, 1)" if lifecycle == "partial" else None,
        qty_type="shares", quantity=10., commission=".25",
        allow_pyramid=lifecycle == "pyramid", max_pyramid=2)]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("lifecycle", ["simple", "pyramid", "partial"])
def test_zero_funding_trade_attribution_matches_python_without_changing_economics(side, lifecycle):
    frame = _frame()
    reference = run_backtest(_strategies(side, lifecycle), frame, 100_000., {**OPTIONS, "core": "python"})
    candidate = run_backtest(_strategies(side, lifecycle), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert len(candidate["trades"]) == (2 if lifecycle == "partial" else 1)
    for expected, trade in zip(reference["trades"], candidate["trades"]):
        assert trade["funding_accrual"] == expected["funding_accrual"] == 0.
        assert trade["pnl_incl_funding"] == expected["pnl_incl_funding"] == trade["pnl"]
    plain = run_backtest(_strategies(side, lifecycle), frame, 100_000.,
                         {**OPTIONS, "core": "rust", "accrue_funding": False})
    np.testing.assert_array_equal(candidate["equity_curve"], plain["equity_curve"])
    for funded, unfunded in zip(candidate["trades"], plain["trades"]):
        assert {key: value for key, value in funded.items()
                if key not in {"funding_accrual", "pnl_incl_funding"}} == unfunded


@pytest.mark.parametrize("rate", [.001, -.001, np.nan, np.inf, "mixed"])
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("lifecycle", ["simple", "pyramid", "partial"])
def test_nonzero_funding_trade_attribution_matches_python(rate, side, lifecycle):
    # Each position accrues its bar's funding; a closed piece takes its share (a partial exit leaves the rest on the
    # position) as [PY] driver.py funding_accrued_open. Non-finite rates accrue nothing. Before R29 this fell back.
    frame = _frame(.001 if rate == "mixed" else rate)
    if rate == "mixed":
        frame["funding_rate"] = [.002, np.nan, -.0015, .001, 0., .003, -.002]
    reference = run_backtest(_strategies(side, lifecycle), frame, 100_000., {**OPTIONS, "core": "python"})
    candidate = run_backtest(_strategies(side, lifecycle), frame, 100_000., {**OPTIONS, "core": "rust"})
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [(t["funding_accrual"], t["pnl_incl_funding"]) for t in candidate["trades"]] == [
        (t["funding_accrual"], t["pnl_incl_funding"]) for t in reference["trades"]]
    if rate in (.001, -.001, "mixed"):
        assert any(t["funding_accrual"] != 0. for t in candidate["trades"])


@pytest.mark.parametrize("accrue,matrix", [(False, True), (True, False)])
def test_inactive_funding_attribution_adds_no_trade_fields(accrue, matrix):
    options = {**OPTIONS, "accrue_funding": accrue}
    reference = run_backtest(_strategies(), _frame(.001, matrix=matrix), 100_000., {**options, "core": "python"})
    out = run_backtest(_strategies(), _frame(.001, matrix=matrix), 100_000., {**options, "core": "rust"})
    assert out["core_path"] == "rust", out.get("core_fallback")
    report = compare_results(reference, out, kind="case")
    assert report.passed, report.text()
    assert all("funding_accrual" not in trade and "pnl_incl_funding" not in trade for trade in out["trades"])
