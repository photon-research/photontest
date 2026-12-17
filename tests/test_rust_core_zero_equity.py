"""Zero decision equity on the Rust core, strictly against Python (finish 1b item 3, tests/test_zero_equity_entries.py).

[PY] kernel _allocate / driver _allocate_sched_mask: under the RealTest selector a cap times zero decision equity is
zero room, an unset (+inf) MaxGrossExp included, so zero equity admits no real entry (refused as max_gross_exposure,
the slot used), the same as a negative equity (inf x a negative equity). A positive equity keeps its caps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(strategies, frame, options, capital=1000.0):
    reference = _rows(run_backtest(strategies(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(strategies(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(reference, candidate):
        assert left.get("build_warning_details", []) == right.get("build_warning_details", [])
        assert left.get("refused_entries") == right.get("refused_entries")
    return {row["strategy_name"]: row for row in reference}


def _book(loss_close, later_side="long", later_time="next_open", **later):
    # A short of 10 shares at 100 loses 1000 on 1000 capital when AAA closes at 200: the account is at exactly zero
    # when BBB's setup (bar 6) is decided; at 190 it keeps 100, at 210 it is at -100.
    dates = pd.bdate_range("2025-01-06", periods=10)
    aaa = np.array([100., 100., 100.] + [loss_close] * 7)
    frame = pd.concat([pd.DataFrame({"O": c, "H": c, "L": c, "C": c, "V": 1e6},
                                    index=pd.MultiIndex.from_product([dates, [sym]], names=["date", "symbol"]))
                       for sym, c in (("AAA", aaa), ("BBB", np.full(10, 20.)))]).sort_index()

    def strategies():
        return [AdvancedStrategy(name="loser", side="short", entry_setup="BarNum == 1 and C > 50",
                                 entry_time="next_open", exit_rule="BarsHeld >= 3", qty_type="shares", quantity=10,
                                 max_positions=1),
                AdvancedStrategy(name="later", side=later_side, entry_setup="BarNum == 6 and C < 50",
                                 entry_time=later_time, exit_rule="BarsHeld >= 2", qty_type="shares", quantity=1,
                                 max_positions=1, **later)]
    options = {"selector_mode": "realtest", "allocator_mode": "realtest", "liquidate_on_end": True,
               "allow_negative_free_cash": True, "include_refused_entries": True}
    return strategies, frame, options


EQUITY = {200.: 0., 190.: 100., 210.: -100.}


@pytest.mark.parametrize("loss_close", sorted(EQUITY))
@pytest.mark.parametrize("gross", [None, 2.0, 100.0])  # 100: the old 1.0 guard left 100 of room
@pytest.mark.parametrize("later_side", ["long", "short"])
def test_zero_decision_equity_admits_no_real_entry(loss_close, gross, later_side):
    strategies, frame, options = _book(loss_close, later_side)
    if gross is not None:
        options.update(max_gross_exposure=gross, exposure_mode="weight")
    rows = _strict(strategies, frame, options)
    assert len(rows["loser"]["trades"]) == 1
    assert rows["PORTFOLIO"]["equity_curve"][6] == EQUITY[loss_close]
    assert len(rows["later"]["trades"]) == int(EQUITY[loss_close] > 0)


@pytest.mark.parametrize("loss_close", [200., 190.])
def test_zero_decision_equity_with_side_caps_and_a_close_entry(loss_close):
    strategies, frame, options = _book(loss_close, later_time="this_close")
    options.update(max_long_net_exposure=5.0, max_short_net_exposure=5.0, exposure_mode="weight")
    rows = _strict(strategies, frame, options)
    assert len(rows["later"]["trades"]) == int(loss_close == 190.)


@pytest.mark.parametrize("es_close", [120., 118., 122.])
@pytest.mark.parametrize("reduce", [False, True])
def test_zero_decision_equity_under_the_futures_cash_floor(es_close, reduce):
    # The one Reduce shape the Rust core runs: a single-strategy futures MinFreeCash floor. One ES contract short at
    # 100 (point value 50) loses 1000 on 1000 capital at 120 (zero), keeps 100 at 118, is at -100 at 122; the
    # strategy's later NQ setup is admitted only above zero.
    dates = pd.bdate_range("2025-01-06", periods=10)
    frame = pd.concat([pd.DataFrame({"O": c, "H": c, "L": c, "C": c, "V": 1e6},
                                    index=pd.MultiIndex.from_product([dates, [sym]], names=["date", "symbol"]))
                       for sym, c in (("ES", np.array([100.] * 3 + [es_close] * 7)), ("NQ", np.full(10, 20.)))]
                      ).sort_index()
    strategies = lambda: [AdvancedStrategy(
        name="f", side="short", entry_setup="(BarNum == 1 and C > 50) or (BarNum == 6 and C < 50)",
        entry_time="next_open", exit_rule="BarsHeld >= 3", qty_type="shares", quantity=1, max_positions=2,
        futures_margin="0", reduce=reduce)]
    options = {"point_value": 50, "selector_mode": "realtest", "allocator_mode": "realtest", "liquidate_on_end": True,
               "allow_negative_free_cash": True, "include_refused_entries": True,
               "stats_groups": {"floor": {"strategies": ["f"], "min_free_cash": 0}}}
    rows = _strict(strategies, frame, options)
    assert sorted(t["symbol"] for t in rows["f"]["trades"]) == (["ES", "NQ"] if es_close == 118. else ["ES"])
