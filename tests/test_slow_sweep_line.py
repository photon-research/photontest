"""A sweep on the slower Python engine says how long it takes, once, from the time of its first test."""
import warnings

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.rust.dispatch import CoreFallbackWarning, slow_sweep_line
from photontest.research import optimizer

PYTHON = {"core_path": "python", "core_fallback": {"requested": "rust", "reason": "RankN is not in the fast engine yet"}}


def test_the_sentence():
    assert slow_sweep_line([PYTHON], 40.0, 199) == ("About 2 hours for the 199 tests left: this strategy uses the slower Python engine, "
                                                    "because RankN is not in the fast engine yet.")
    assert slow_sweep_line(PYTHON, 40.0, 199, workers=4) == ("About 33 minutes for the 199 tests left: this strategy uses the slower "
                                                             "Python engine, because RankN is not in the fast engine yet.")
    assert slow_sweep_line({"core_path": None}, 70.0, None) == "About 1 minute for each test: this strategy uses the slower Python engine."
    assert slow_sweep_line([PYTHON], 2.0, 10) is None       # soon done
    assert slow_sweep_line([{"core_path": "rust"}], 40.0, 5000) is None
    assert slow_sweep_line({}, 40.0, 5000) is None          # a test that failed says nothing


def _slow(monkeypatch, core, seconds=30.0):
    """An engine whose tests take ``seconds`` on the clock the optimizer reads."""
    clock = [0.0]
    monkeypatch.setattr(optimizer.time, "perf_counter", lambda: clock[0])

    def run(strategies, cache, capital, options=None):
        clock[0] += seconds
        return {**core, "strategy_name": "s", "trades": [], "equity_curve": [1.0, 1.0], "metrics": {}}

    monkeypatch.setattr(optimizer._eng, "run_backtest_advanced_fast", run)


@pytest.mark.parametrize("core, said", [(PYTHON, 1), ({"core_path": "rust"}, 0)], ids=["python", "rust"])
def test_a_sweep_from_python_says_it_once(monkeypatch, core, said):
    _slow(monkeypatch, core)
    build = lambda config: ([AdvancedStrategy(name="s", side="long", entry_setup="C > 0", exit_rule="0")], {})
    frame = pd.DataFrame({"C": [1.0]}, index=pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-02"), "A")], names=["date", "symbol"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optimizer.optimize(build, frame, {"n": list(range(9))}, objective=lambda metrics, port: 0.0)
    lines = [str(item.message) for item in caught if item.category is CoreFallbackWarning]
    assert len(lines) == said and all(line.startswith("About 4 minutes for the 8 tests left: ") for line in lines), lines


def test_a_script_says_it_after_its_plan(tmp_path, monkeypatch):
    from photontest import run_rts
    from photontest.engine.rust import dispatch

    days = pd.bdate_range("2024-01-02", periods=40)
    pd.DataFrame({"Date": days, "Symbol": "AAA", "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1e6}).to_csv(
        tmp_path / "bars.csv", index=False)
    script = tmp_path / "s.rts"
    script.write_text("""Settings:
    DataFile: bars.csv
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Parameters:
    N: from 1 to 6

Strategy: S
    Side: Long
    EntrySetup: C > MA(C, 3) - 1
    ExitRule: BarsHeld >= N
    Quantity: 10
""")
    monkeypatch.setattr(dispatch, "slow_sweep_line", lambda results, seconds, left: slow_sweep_line(results, 50.0, left))
    said = []
    run_rts(script, mode="optimize", engine_options={"core": "python"}, announce=said.append, trial_log=False)
    assert len(said) == 2 and said[1] == "About 4 minutes for the 5 tests left: this strategy uses the slower Python engine.", said
