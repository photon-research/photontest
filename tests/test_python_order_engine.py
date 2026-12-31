"""Python order-mode strategies run on the main engine (stage 4.1: engine_protocol.py removed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.engine.driver as driver
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


def _frame(close, opens=None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    opens = close if opens is None else np.asarray(opens, dtype=float)
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=len(close), freq="B"), ["AAA"]], names=["date", "symbol"]
    )
    frame = pd.DataFrame(
        {"O": opens, "H": np.maximum(opens, close) + 0.5, "L": np.minimum(opens, close) - 0.5,
         "C": close, "V": 1e6},
        index=index,
    )
    frame.attrs.update(
        account_model="usd_cash_equities", python_worker_boundary="diagnostic_in_process",
        instrument_metadata_by_symbol={"AAA": {"price_currency": "USD", "point_value": 1}},
    )
    return frame


class _Recorder(PythonStrategy):
    name = "recorder"
    max_positions = 1
    qty_type = "shares"
    quantity = 10.0

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, float, float, int]] = []

    def compile_entries(self, cache):
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[0] = True
        return entries

    def on_exit(self, ctx):
        self.seen.append((ctx.bar, ctx.equity, ctx.cash, ctx.num_active_positions))
        return False


def test_order_hooks_run_on_the_python_loop(monkeypatch):
    paths = []
    original = driver.run_simulation

    def capture(*args, **kwargs):
        state = original(*args, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(driver, "run_simulation", capture)
    strategy = _Recorder()
    run_backtest_protocol(strategy, _frame([100.0, 101.0, 102.0, 103.0]), 100_000.0)
    # One run of the Python loop, and it asked the hook at each close with a position (the Rust core has no hooks).
    assert paths == [None]
    assert [bar for bar, *_ in strategy.seen] == [1, 2]


def test_hooks_see_the_book_at_the_decision_close():
    # Opens differ from closes: a decision at a bar's close must not see the next bar's open.
    close = [100.0, 101.0, 102.0, 103.0, 104.0]
    opens = [100.0, 110.0, 120.0, 130.0, 140.0]
    strategy = _Recorder()
    result = run_backtest_protocol(strategy, _frame(close, opens), 100_000.0)
    assert [bar for bar, *_ in strategy.seen] == [1, 2, 3]
    for bar, equity, cash, positions in strategy.seen:
        assert equity == pytest.approx(result["equity_curve"][bar])
        assert cash == pytest.approx(100_000.0 - 10 * 110.0)
        assert positions == 1


class _MovingAverage(PythonStrategy):
    name = "ma"
    max_positions = 1

    def indicator_requests(self):
        return ["ma_3"]

    def compile_entries(self, cache):
        return np.zeros_like(cache.C, dtype=bool)

    def evaluate_exit(self, *args):
        return False


def test_requested_indicators_stay_out_of_the_callers_cache():
    frame = _frame(np.linspace(100.0, 110.0, 10))
    cache = SharedDataCache.from_df(frame)
    cache.account_model = frame.attrs["account_model"]
    cache.instrument_metadata_by_symbol = frame.attrs["instrument_metadata_by_symbol"]
    cache.python_worker_boundary = "diagnostic_in_process"
    before = dict(cache.extra_matrices or {})
    run_backtest_protocol(_MovingAverage(), cache, 100_000.0)
    assert dict(cache.extra_matrices or {}).keys() == before.keys()


class _SplitWatcher(PythonStrategy):
    name = "split_watcher"
    max_positions = 1
    qty_type = "shares"
    quantity = 10.0

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, float, float, float]] = []

    def compile_entries(self, cache):
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[0] = True
        return entries

    def on_exit(self, ctx):
        self.seen.append((ctx.bar, ctx.fill_price, ctx.unrealized_pnl, ctx.positions[0].fill_price))
        return ctx.unrealized_pnl > 500


def test_exit_hook_reads_its_own_position_at_the_decision_close_across_a_split():
    # 8a finding 3: 10 shares bought at 100 on raw prices; a 2:1 split at the bar-3 open (50) is applied before
    # bar 2's NextOpen exit decision runs. The hook used the live 20 shares at basis 50 against bar 2's raw close
    # of 100: unrealized 1,000 instead of 0, and it sold. It reads its own cell from the bar-2 close book.
    close = np.array([100.0, 100.0, 100.0, 50.0, 50.0, 50.0])
    frame = _frame(close)
    frame["split_ratio"] = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0]
    strategy = _SplitWatcher()
    result = run_backtest_protocol(strategy, frame, 100_000.0, options={"corporate_action_policy": "separate_actions"})
    assert [(bar, fill, pnl) for bar, fill, pnl, _ in strategy.seen][:2] == [(1, 100.0, 0.0), (2, 100.0, 0.0)]
    assert all(own == book for _, own, _, book in strategy.seen)
    assert all(trade.get("exit_reason") != "rule" for trade in result["trades"] if trade["exit_date"] <= 3)
    assert not [trade for trade in result["trades"] if trade["exit_date"] == 3]


class _SplitStopWatcher(PythonStrategy):
    name = "split_stop_watcher"
    max_positions = 1
    qty_type = "shares"
    quantity = 10.0

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[int, float, float]] = []

    def compile_entries(self, cache):
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[0] = True
        return entries

    def on_exit(self, ctx):
        return False

    def on_exit_stop(self, ctx):
        self.seen.append((ctx.bar, ctx.fill_price, ctx.unrealized_pnl))
        return ctx.fill_price * 0.5


def test_exit_stop_hook_reads_its_own_position_at_the_decision_close_across_a_split():
    # 8b C: the stop resting on the split bar 3 is set from bar 2 (raw close 100): its own fill price there is 100
    # and its unrealized P&L 0, not the split's 50 and 1,000
    close = np.array([100.0, 100.0, 100.0, 50.0, 50.0, 50.0])
    frame = _frame(close)
    frame["split_ratio"] = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0]
    strategy = _SplitStopWatcher()
    run_backtest_protocol(strategy, frame, 100_000.0, options={"corporate_action_policy": "separate_actions"})
    assert (2, 100.0, 0.0) in strategy.seen


def test_a_python_strategy_names_its_engine_and_the_right_call():
    from photontest.engine.run import run_backtest

    frame = _frame([100.0, 101.0, 102.0, 103.0])
    result = run_backtest_protocol(_Recorder(), frame, 100_000.0)
    assert result["core_path"] == "python"
    assert [e["message"] for e in result["warning_events"]] == ["Python strategy: runs on the Python engine"]
    for core in ({}, {"core": "rust"}, {"core": "python"}):
        with pytest.raises(ValueError, match="run_backtest_protocol"):
            run_backtest(_Recorder(), frame, 100_000.0, core)


@pytest.mark.parametrize("options, words", [
    ({"currency": "EUR"}, "Currency"), ({"idle_cash": "4"}, "IdleCash"), ({"shrink_to_fit": 0.5}, "ShrinkToFit"),
    ({"core": "rust_only"}, "rust_only"),
    ({"stats_groups": {"g": {"strategies": ["recorder"], "max_positions": 1}}}, "keeps max_positions only with"),
], ids=["currency", "idle_cash", "shrink_to_fit", "rust_only", "group"])
def test_a_python_strategy_refuses_what_its_engine_would_drop(options, words):
    with pytest.raises((ValueError, RuntimeError), match=words):
        run_backtest_protocol(_Recorder(), _frame([100.0, 101.0, 102.0, 103.0]), 100_000.0, options)
