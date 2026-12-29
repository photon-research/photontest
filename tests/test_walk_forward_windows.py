"""A walk-forward window's numbers are those of its own bars, on indicators that saw all earlier bars.

Worked by hand: one symbol, bought with the whole account at the open, which is always the close before.
"""
from __future__ import annotations

import gc
import math
import weakref

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.metrics.calculator import MetricsCalculator
from photontest.research.result_slicing import join_windows, slice_economic_result
from photontest.research.walk_forward import cross_validated_optimize, walk_forward_optimize

# Three days each: flat; +10%, 0, +10%; -10%, +10%, -10%.
CLOSES = [100.0, 100.0, 100.0, 110.0, 110.0, 121.0, 108.9, 119.79, 107.811]
# 150 days at 200, 110 at 100, 40 at 110 or 105. The last 200-day average is (50 x 200 + 110 x 100 + 20 x 215) / 200
# = 126.5, and it was higher before: 110 is never above it. It is above the average of the last 60 or 100 days.
FALLEN = [200.0] * 150 + [100.0] * 110 + [110.0, 105.0] * 20


def _bars(closes):
    opens = [closes[0], *closes[:-1]]
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=len(closes)), ["AAA"]],
                                       names=["date", "symbol"])
    return pd.DataFrame({"O": opens, "H": np.maximum(opens, closes), "L": np.minimum(opens, closes), "C": closes,
                         "V": 1e6}, index=index)


def _build(entry, options=None, **fields):
    def build(_config):
        return [pt.AdvancedStrategy(name="A", side="long", entry_setup=entry, exit_rule="0", entry_time="next_open",
                                    exit_time="next_open", qty_type="percent", quantity=1.0, max_positions=1,
                                    **fields)], {"core": "rust_only", **(options or {})}
    return build


def _final_equity(_metrics, row):
    return row["final_equity"]


def _sharpe(returns, script):
    # A script's Sharpe divides by the population deviation (RealTest's), every other by the sample's.
    return np.mean(returns) / np.std(returns, ddof=0 if script else 1) * math.sqrt(252)


@pytest.mark.parametrize("script", [False, True], ids=["python", "imported script"])
def test_every_number_of_a_window_is_from_its_own_days(script):
    build = _build("C > 0", **({"realtest_compounded": True} if script else {}))
    result = walk_forward_optimize(build, _bars(CLOSES), {"x": [1]}, objective="sharpe", n_windows=2, anchored=False,
                                   warmup_bars=3)
    window = result.windows[1]

    training, test = [0.10, 0.0, 0.10], [-0.10, 0.10, -0.10]
    assert window.oos_metrics["Sharpe"] == pytest.approx(_sharpe(test, script), rel=1e-5)
    assert window.oos_return == pytest.approx(0.891 - 1)
    assert window.oos_metrics["MaxDD"] == pytest.approx(10.9)
    assert window.is_metrics["NetProfit"] == pytest.approx(21_000)
    assert window.is_objective == pytest.approx(_sharpe(training, script), rel=1e-5)
    assert window.oos_opening_equity == pytest.approx(121_000)
    assert window.oos_metrics["NetProfit"] == pytest.approx(121_000 * (0.891 - 1))
    assert window.wfe == pytest.approx(_sharpe(test, script) / _sharpe(training, script), rel=1e-5)
    assert result.oos_equity[-1] == pytest.approx(100 * 1.21 * 0.891)


def test_a_training_that_lost_has_no_efficiency():
    """A loss over a loss would read as better than in training."""
    falling = [100.0, 100.0, 100.0, 90.0, 90.0, 81.0, 72.9, 80.19, 72.171]
    result = walk_forward_optimize(_build("C > 0"), _bars(falling), {"x": [1]}, objective="sharpe", n_windows=2, anchored=False, warmup_bars=3)
    lost = [window for window in result.windows if window.is_objective is not None and window.is_objective < 0]
    assert lost and all(window.oos_metrics["Sharpe"] is not None and window.wfe is None for window in lost)


@pytest.mark.parametrize("options", [{}, {"rt_use_available_bars": False}], ids=["part averages", "full averages"])
def test_a_200_day_average_reads_200_days_in_every_window(options):
    build, bars = _build("C > MA(C, 200)", options), _bars(FALLEN)
    result = walk_forward_optimize(build, bars, {"x": [1]}, objective=_final_equity, in_sample_bars=100, oos_bars=20,
                                   anchored=False)
    assert len(result.windows) == 10
    assert [window.is_objective for window in result.windows] == [100_000.0] * 10
    assert [window.oos_return for window in result.windows] == [0.0] * 10
    folds = cross_validated_optimize(build, bars, {"x": [1]}, objective=_final_equity, n_splits=3).scored[0]
    assert folds.validation_fold_scores == [100_000.0] * 3


@pytest.mark.parametrize("start", ["analysis_start", "start_idx"])
def test_a_strategys_own_later_start_stays(start):
    """The test window is days 7 to 9 and its run-in the three days before. The strategy starts inside the run-in, on
    day 6: it buys at the open of that day, 110, so the window opens with 100,000 x 121 / 110."""
    bars = _bars(CLOSES)
    own = {"analysis_start": str(bars.index[5][0])[:10], "start_idx": 5}[start]
    result = walk_forward_optimize(_build("C > 0", {start: own}), bars, {"x": [1]}, objective=_final_equity,
                                   n_windows=2, anchored=False, warmup_bars=3, error_policy="skip")
    window = result.windows[1]
    assert window.status == "ok"
    assert window.is_objective == pytest.approx(110_000)
    assert window.oos_opening_equity == pytest.approx(110_000)
    assert window.oos_return == pytest.approx(0.891 - 1)


def test_capturing_candidates_keeps_no_table_per_window(monkeypatch):
    from photontest.research import optimizer

    seen, most, real = {}, [], optimizer._eng.run_backtest_advanced_fast

    def watched(strategies, cache, *args, **kwargs):
        seen[id(cache)] = weakref.ref(cache)
        gc.collect()  # count what the walk-forward holds, not what waits for the collector
        most.append(sum(table() is not None for table in seen.values()))
        return real(strategies, cache, *args, **kwargs)

    monkeypatch.setattr(optimizer._eng, "run_backtest_advanced_fast", staticmethod(watched))
    result = walk_forward_optimize(_build("C > 0"), _bars(CLOSES * 4), {"x": [1, 2]}, objective=_final_equity,
                                   n_windows=8, capture_candidate_oos=True)
    assert result.candidate_oos_returns["status"] == "ok"
    assert max(most) <= 3  # one window's training and test tables, and the last window's


def test_held_out_prices_move_no_training_score_in_cross_validation():
    """The middle fold and the gap after it get other prices; what is learned on the days around them stays."""
    held_out = slice(20, 46)
    closes = [100.0 + (3 * day) % 7 for day in range(60)]
    other = list(closes)
    other[held_out] = [500.0] * 26

    def scores(prices):
        def build(config):
            return _build(f"C > MA(C, {config['n']})")(config)
        found = cross_validated_optimize(build, _bars(prices), {"n": [2, 10]}, objective=_final_equity, n_splits=3,
                                         embargo_frac=0.1)
        return ([row.fold_results[1]["training_score"] for row in found.scored], found.fold_winners[1])

    assert scores(closes) == scores(other)


@pytest.mark.parametrize("compounded, start, prior, fall", [(True, 110.0, 0.0, 10.0), (False, 100.0, 10.0, 11.0)])
def test_a_script_row_is_cut_with_its_own_accounting(compounded, start, prior, fall):
    """Profits +10, -11, +9.9 on 100; the window is the last two days. Without compounding it is measured on 100 again."""
    dates = list(pd.bdate_range("2024-01-01", periods=3))
    row = {"equity_curve": [110.0, 99.0, 108.9], "equity_curve_percent": [110.0, 99.0, 108.9], "percent_start": 100.0,
           "initial_capital": 100.0, "final_equity": 108.9, "bar_dates": dates, "trades": [],
           "realtest_compounded": compounded, "realtest_start_equity": 100.0, "realtest_first_entry_date": str(dates[0]),
           "realtest_period_profit": [10.0, -11.0, 9.9], "realtest_period_allocation": [100.0, 110.0, 99.0]}
    cut = slice_economic_result(row, start=1, stop=3)

    assert cut["realtest_period_profit"] == [-11.0, 9.9]
    assert (cut["realtest_start_equity"], cut["realtest_prior_profit"], cut["percent_start"]) == (start, prior, start)
    assert cut["realtest_first_entry_date"] == dates[0]  # held when the window opens
    metrics = MetricsCalculator(cut).calculate_all()
    assert metrics["NetProfit"] == pytest.approx(-1.1)
    assert metrics["MaxDD"] == pytest.approx(fall)  # from 110 to 99


def test_the_table_of_a_window_has_each_days_own_return():
    row = {"equity_curve": [100.0, 110.0, 99.0, 108.9], "initial_capital": 100.0, "trades": []}
    whole, cut = (MetricsCalculator(item).table()["return"].tolist()
                  for item in (row, slice_economic_result(row, start=1, stop=4)))
    assert whole == pytest.approx([0.0, 0.10, -0.10, 0.10])
    assert cut == pytest.approx([0.10, -0.10, 0.10])


def test_joined_windows_grow_from_the_level_the_last_one_ended_on():
    dates, curve = join_windows([(["a", "b"], [110.0, 121.0], 100.0), (["x"], [5.0], 0.0), (["c"], [180.0], 200.0)], 50.0)
    assert dates == ["a", "b", "c"]
    assert curve == pytest.approx([55.0, 60.5, 54.45])
