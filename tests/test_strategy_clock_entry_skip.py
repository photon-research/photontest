"""EntrySkip and a formula StrategyScore read market values on the strategy clock."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.engine_fixtures import make_ohlcv

# The setup bar always has C > O, so EntrySkip ``C < O`` can never fire when it
# reads the same strategy-clock bar as EntrySetup.
_NEVER_SKIPS = "C < O"


def _daily() -> pd.DataFrame:
    return make_ohlcv(n_bars=160, symbols=("AAA", "BBB", "CCC", "DDD"), seed=123, freq="B")


def _intraday(days: int = 4, symbols=("AAA", "BBB")) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    stamps = []
    for day in pd.bdate_range("2025-01-06", periods=days):
        stamps += list(pd.date_range(day + pd.Timedelta("09:35:00"), day + pd.Timedelta("16:00:00"), freq="5min"))
    index = pd.DatetimeIndex(stamps)
    frames = {}
    for symbol in symbols:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(index))))
        open_ = np.r_[close[0], close[:-1]]
        frames[symbol] = pd.DataFrame(
            {"O": open_, "H": np.maximum(open_, close) * 1.001, "L": np.minimum(open_, close) * 0.999,
             "C": close, "V": 1000.0},
            index=index,
        )
    frame = pd.concat(frames, names=["symbol", "date"]).swaplevel().sort_index()
    frame.attrs.update(timeframe="5m", bar_label="end")
    return frame


def _strategy(**fields) -> AdvancedStrategy:
    base = dict(name="s", side="long", entry_setup="C > O", exit_rule="bars_held >= 2",
                max_positions=4, qty_type="shares", quantity=5)
    base.update(fields)
    return AdvancedStrategy(**base)


def _trades(result) -> list[tuple]:
    results = result if isinstance(result, list) else [result]
    return sorted(
        (str(trade["entry_date"]), str(trade["symbol"]), str(trade["exit_date"]), round(float(trade["pnl"]), 9))
        for item in results
        if item.get("strategy_name") != "PORTFOLIO"
        for trade in item.get("trades", [])
    )


@pytest.mark.parametrize("entry_time", ["this_close", "next_open"])
@pytest.mark.parametrize("clock", [{"bar_size": "weekly"}, {"decision_timeframe": "1w"}])
def test_entry_skip_reads_the_strategy_clock_bar(clock, entry_time):
    frame = _daily()
    baseline = _trades(run_backtest(_strategy(entry_time=entry_time, **clock), frame))
    skipped = _trades(run_backtest(_strategy(entry_time=entry_time, entry_skip=_NEVER_SKIPS, **clock), frame))

    assert baseline
    assert skipped == baseline


def _after_first_session(frame, trades):
    # No completed daily value exists in the first session: a comparison with it is
    # missing (compare_values), and a missing EntrySkip skips (native CMP-05c control).
    first_session = frame.index.get_level_values("date").normalize() == pd.Timestamp("2025-01-06")
    first_session_rows = int(np.count_nonzero(first_session)) // 2
    return [trade for trade in trades if int(trade[0]) >= first_session_rows]


def test_intraday_entry_skip_and_strategy_score_accept_daily_wrappers():
    frame = _intraday()
    options = dict(timeframe="5m", liquidate_on_end=True)
    baseline = _trades(run_backtest(_strategy(max_positions=2), frame, options=options))

    skipped = run_backtest(_strategy(max_positions=2, entry_skip="daily(C) > 1e9"), frame, options=options)
    scored = run_backtest(_strategy(max_positions=2, strategy_score="daily(C)"), frame, options=options)

    assert baseline
    assert _trades(skipped) == _after_first_session(frame, baseline)
    assert _trades(scored) == baseline


def test_intraday_entry_skip_accepts_daily_data_definition():
    frame = _intraday()
    options = dict(timeframe="5m", liquidate_on_end=True)
    baseline = _trades(run_backtest(_strategy(max_positions=2), frame, options=options))
    definitions = {"DC": {"expression": "C", "bar_size": "1d"}}

    kept = run_backtest(_strategy(max_positions=2, entry_skip="DC > 1e9"), frame,
                        options={**options, "data_definitions": definitions})
    blocked = run_backtest(_strategy(max_positions=2, entry_skip="DC > 0"), frame,
                           options={**options, "data_definitions": definitions})

    # The first session has no completed daily value: DC > 1e9 is missing there and skips.
    missing = _trades(run_backtest(_strategy(max_positions=2, entry_skip="isnan(DC)"), frame,
                                   options={**options, "data_definitions": definitions}))
    assert missing and len(missing) < len(baseline)
    assert _trades(kept) == missing
    # First-session skips are missing, later ones true: no entry survives.
    assert _trades(blocked) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"entry_skip": "random() < 0.05"},
        {"entry_skip": "bogusname > 0"},
        {"setup_skip": "bogusname"},
        {"entry_setup": "bogusname > 0"},
        {"strategy_score": "bogusname"},
    ],
)
def test_weekly_unevaluable_expression_fails_instead_of_becoming_nan(fields):
    with pytest.raises(ValueError, match="bogusname|random"):
        run_backtest(_strategy(bar_size="weekly", entry_time="this_close", **fields), _daily())


_BASE_CLOCK_RUNTIME_FORMS = [
    "C > BBTOP(20, 2)",
    "C < BBBOT(20, 2)",
    "Correl(C, O, 5) < -0.5",
    "C < SessionOpen * 0.99",
]


@pytest.mark.parametrize("expression", _BASE_CLOCK_RUNTIME_FORMS)
def test_daily_entry_skip_and_score_keep_runtime_evaluation_beside_unrelated_data(expression):
    frame = _daily()
    data = {"data_definitions": {"WK": {"expression": "C", "bar_size": "weekly"}}}

    def skip(**options):
        return _trades(run_backtest(_strategy(entry_skip=expression), frame, options=options or None))

    def score(**options):
        strategies = [_strategy(name="a", strategy_score=expression),
                      _strategy(name="b", strategy_score="0.5", max_positions=2)]
        return _trades(run_backtest(strategies, frame, options=options or None))

    assert skip(**data) == skip()
    assert score(**data) == score()


@pytest.mark.parametrize("expression", _BASE_CLOCK_RUNTIME_FORMS)
def test_intraday_entry_skip_keeps_runtime_evaluation_beside_hour_context(expression):
    frame = _intraday()
    options = dict(timeframe="5m", liquidate_on_end=True)
    setup = "C > O and Hour >= 10"
    baseline = _trades(run_backtest(_strategy(max_positions=2, entry_setup=setup), frame, options=options))

    never = run_backtest(_strategy(max_positions=2, entry_setup=setup, entry_skip=f"({expression}) and C < 0"),
                         frame, options=options)
    skipped = run_backtest(_strategy(max_positions=2, entry_setup=setup, entry_skip=expression),
                           frame, options=options)

    assert _trades(never) == baseline
    assert 0 < len(_trades(skipped)) <= len(baseline)


@pytest.mark.parametrize("expression", _BASE_CLOCK_RUNTIME_FORMS[:3])
def test_weekly_entry_skip_evaluates_band_and_correlation_forms_on_the_clock(expression):
    # Exact values against pre-aggregated weekly bars: test_strategy_clock_functions.py.
    frame = _daily()
    weekly = dict(bar_size="weekly", entry_time="this_close")
    baseline = _trades(run_backtest(_strategy(**weekly), frame))

    # C < 0 first: a missing warmup value on the left would skip (left-to-right missing rule)
    never = _trades(run_backtest(_strategy(**weekly, entry_skip=f"C < 0 and ({expression})"), frame))
    skipped = _trades(run_backtest(_strategy(**weekly, entry_skip=expression), frame))
    negated = _trades(run_backtest(_strategy(**weekly, entry_setup=f"C > O and not ({expression})"), frame))

    assert never == baseline
    assert skipped == negated


def test_weekly_entry_skip_with_session_open_fails_clearly():
    with pytest.raises(ValueError, match="SessionOpen cannot be evaluated on the weekly strategy clock"):
        run_backtest(_strategy(bar_size="weekly", entry_time="this_close", entry_skip=_BASE_CLOCK_RUNTIME_FORMS[3]), _daily())


def test_weekly_order_net_exp_and_side_stay_runtime_identifiers():
    frame = _daily()
    weekly = dict(bar_size="weekly", entry_time="this_close")
    baseline = _trades(run_backtest(_strategy(**weekly), frame))

    assert _trades(run_backtest(_strategy(**weekly, setup_skip="OrderNetExp > 0.5"), frame)) == baseline
    # OrderNetExp is the allocation pass's order exposure; EntrySkip runs at the fill (it read 0): refused
    with pytest.raises(ValueError, match="entry_skip does not support runtime identifiers: OrderNetExp"):
        run_backtest(_strategy(**weekly, entry_skip="OrderNetExp > 0.5"), frame)
    # side has no value before the entry fills (it read 0, so "side > 0" never skipped): refused
    with pytest.raises(ValueError, match="entry_skip does not support runtime identifiers: side"):
        run_backtest(_strategy(**weekly, entry_skip="side > 0"), frame)
