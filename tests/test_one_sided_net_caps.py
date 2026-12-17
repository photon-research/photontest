"""One-sided net caps and book reads (owner decision 2026-11-15), on every engine.

E1: MinNetExp/MaxNetExp (and MinNetInv/MaxNetInv) are one-sided: a long meets only the upper bound, a short only
the lower bound, so a trade that moves net back toward its band is never blocked or resized.
E2: a position whose market exit at the next open is decided at a close is out of that close's book; an exit rule
sees the exits already taken earlier in the same open pass (strategy, then symbol order).
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_step_inputs import _simulate, _digest


def _frame():
    index = pd.MultiIndex.from_product([pd.date_range('2025-01-06', periods=5), ['AAA']],
                                      names=['date', 'symbol'])
    return pd.DataFrame({'O': 100., 'H': 101., 'L': 99., 'C': 100., 'V': 10000.,
                         'entry': [True, False, False, False, False]}, index=index)


def _shares(side, options):
    strategy = AdvancedStrategy('S', side, 'entry', '0', quantity=10., qty_type='shares')
    strategy.entry_time = 'next_open'
    base = {'allocator_mode': 'realtest', 'use_prev_bar_for_entries': False, 'liquidate_on_end': True,
            'exposure_mode': 'weight'}
    _, loop, _ = _simulate([strategy], _frame(), dict(base, **options, bar_core='off'), 10000.)
    _, core, _ = _simulate([strategy], _frame(), dict(base, **options, bar_core='auto'), 10000.)
    assert core.core_path == 'core'
    assert _digest(core) == _digest(loop)
    return sum(trade['shares'] for trade in loop.trades[0])


@pytest.mark.parametrize('reduce', [False, True])
@pytest.mark.parametrize('side,options', [
    # Net 0 is below a MinNetExp of 50 %: a 10 % long moves net toward the band and fills in full.
    ('long', {'min_net_exposure': .5}),
    # Net 0 is above a MaxNetExp of -50 %: a 10 % short moves net toward the band and fills in full.
    ('short', {'max_net_exposure': -.5}),
    # The same through a StatsGroup.
    ('long', {'stats_groups': {'Risk': {'strategies': ['S'], 'min_net_exposure': .5}}}),
    ('short', {'stats_groups': {'Risk': {'strategies': ['S'], 'max_net_exposure': -.5}}}),
    # Dollar net bounds.
    ('long', {'stats_groups': {'Risk': {'strategies': ['S'], 'min_net_invested': 5000.}}}),
    ('short', {'stats_groups': {'Risk': {'strategies': ['S'], 'max_net_invested': -5000.}}}),
])
def test_a_trade_toward_the_net_band_is_never_blocked_or_resized(side, options, reduce):
    assert _shares(side, dict(options, reduce=reduce)) == pytest.approx(10.)


@pytest.mark.parametrize('side,options,expected', [
    # The bound on the side the trade moves to still applies: Reduce cuts the long to MaxNetExp 5 % ...
    ('long', {'max_net_exposure': .05, 'reduce': True}, 5.),
    # ... and a short that would take net below MinNetExp -5 % is skipped (MinNetExp does not reduce shorts).
    ('short', {'min_net_exposure': -.05, 'reduce': True}, 0.),
    ('long', {'max_net_exposure': .05}, 0.),
])
def test_the_bound_on_the_trade_side_still_applies(side, options, expected):
    assert _shares(side, options) == pytest.approx(expected)


pytest.importorskip("photon_rust_core")


def _hourly(days=6, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=24 * days, freq="h")
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC")):
        close = 100.0 * (1 + k) * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        open_ = np.r_[close[0], close[:-1]]
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.004,
                                    "L": np.minimum(open_, close) * 0.996, "C": close, "V": 1000.0,
                                    "date": dates, "symbol": symbol}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


OPTIONS = {"timeframe": "1h", "selector_mode": "realtest", "qty_round_step": 0, "liquidate_on_end": True,
           "exposure_mode": "weight", "fee_model": "commission", "bars_per_session": 24, "trading_days_per_year": 365,
           "allow_multi_strategy_same_symbol": True}


def _both(strategies, options):
    from photontest.engine.rust.compare import compare_results
    reference = run_backtest(strategies, _hourly(), 100000.0, {**options, "core": "python", "bar_core": "off"})
    result = run_backtest(strategies, _hourly(), 100000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    dates = pd.DatetimeIndex(_hourly().index.get_level_values(0).unique())
    at = lambda row: dates[int(row)] if row is not None and 0 <= int(row) < len(dates) else None
    return {r["strategy_name"]: [(at(t["entry_date"]), at(t["exit_date"]), t["symbol"]) for t in r["trades"]]
            for r in (reference[:-1] if isinstance(reference, list) else [reference])}


def test_group_net_caps_are_one_sided_on_rust():
    long_ = AdvancedStrategy(name="L", side="long", qty_type="percent", quantity=0.1, max_positions=3,
                             entry_setup="C > C[1]", exit_rule="BarsHeld >= 2")
    groups = {"Combined": {"strategies": "ALL", "min_net_exposure": 0.5}}
    trades = _both([long_], {**OPTIONS, "stats_groups": groups})
    assert trades.get("L") or trades.get("PORTFOLIO") or next(iter(trades.values())), "a long below MinNetExp trades"


def test_exit_rules_see_exits_already_taken_at_the_same_open():
    # Daily A holds AAA for one day (exit decided at each daily close, filled at the 00:00 open). Hourly B, later in
    # strategy order, exits as soon as A's position is out of the close's book. At the daily close A's exit is
    # decided, so B's exit rule at the next open (evaluated after A's exit) sees it gone: B exits at 00:00 too.
    a = AdvancedStrategy(name="A", side="long", decision_timeframe="1d", qty_type="percent", quantity=0.1,
                         max_positions=1, symbols=["AAA"], entry_setup="BarNum == 2", exit_rule="BarsHeld >= 1")
    held = "Combined(PositionSum(IIF(StratNum == @A, 1, 0)))"
    b = AdvancedStrategy(name="B", side="long", qty_type="percent", quantity=0.05, max_positions=1,
                         symbols=["BBB"], entry_setup=f"{held} > 0", exit_rule=f"{held} == 0")
    trades = _both([a, b], OPTIONS)
    (a_entry, a_exit, _), = trades["A"]
    assert a_exit.hour == 0
    assert trades["B"] and trades["B"][0][1] == a_exit


def _a_and_b(b_exit_rule, frame=None, b_entry_time=None):
    a = AdvancedStrategy(name="A", side="long", decision_timeframe="1d", qty_type="percent", quantity=0.1,
                         max_positions=1, symbols=["AAA"], entry_setup="BarNum == 2", exit_rule="BarsHeld >= 1")
    held = "Combined(PositionSum(IIF(StratNum == @A, 1, 0)))"
    b = AdvancedStrategy(name="B", side="long", qty_type="percent", quantity=0.05, max_positions=1,
                         symbols=["BBB"], entry_setup=f"{held} > 0", exit_rule=b_exit_rule.format(held=held))
    return [a, b]


def _delayed_exit_case():
    """AAA trades no volume at the 00:00 open where A's exit was due (allow_no_volume=False), so A's exit does not
    fill there; A counts again, its exit is decided again at the next daily close and fills at the following open."""
    frame = _hourly()
    reference = run_backtest(_a_and_b("{held} == 0"), frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    dates = pd.DatetimeIndex(frame.index.get_level_values(0).unique())
    a_exit = dates[int(next(r for r in reference if r["strategy_name"] == "A")["trades"][0]["exit_date"])]
    close = float(frame.loc[(a_exit - pd.Timedelta(hours=1), "AAA"), "C"])
    frame.loc[(a_exit, "AAA"), ["O", "H", "L", "C", "V"]] = [close, close, close, close, 0.0]  # flat, no volume
    strategies = _a_and_b("{held} == 0")
    strategies[0].allow_no_volume = False
    return strategies, frame, a_exit


def _trades_at(result, frame):
    dates = pd.DatetimeIndex(frame.index.get_level_values(0).unique())
    at = lambda row: dates[int(row)] if row is not None and 0 <= int(row) < len(dates) else None
    return {r["strategy_name"]: [(at(t["entry_date"]), at(t["exit_date"]), t["symbol"]) for t in r["trades"]]
            for r in result[:-1]}


def test_a_delayed_exit_leaves_the_decision_close_book_when_decided():
    # B decides its 00:00 exit at the 23:00 close, the close that also decides A's full exit. Whether A's exit fills
    # depends on the 00:00 bar's volume, which that close cannot know (and the live step sends both orders before the
    # open). So A is out of that close's book when its exit is decided: B exits at the blocked open, and A, still
    # held, exits one day later (RUST_CORE_SEMANTICS book reads; E0 2026-11-26).
    strategies, frame, a_exit = _delayed_exit_case()
    result = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "rust"})
    assert result[-1]["core_path"] == "rust" and not result[-1].get("core_fallback")
    trades = _trades_at(result, frame)
    (_, a_fill, _), = trades["A"]
    assert a_fill > a_exit
    assert trades["B"][0][1] == a_exit


@pytest.mark.xfail(strict=True, reason="KNOWN_BUGS MaxNewPos-Book-1: Python keeps A in the decision-close book "
                                       "until its exit fills")
def test_python_a_delayed_exit_leaves_the_decision_close_book_when_decided():
    strategies, frame, a_exit = _delayed_exit_case()
    trades = _trades_at(run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"}),
                        frame)
    assert trades["B"][0][1] == a_exit


def test_a_this_close_order_sees_the_position_that_exits_at_the_next_open():
    # A ThisClose order executes at its decision close, before the next-open exit, so the exiting position still
    # counts for it: B (ThisClose, skips while A is held) never enters at the close that decides A's exit.
    strategies = _a_and_b("1")
    b = strategies[1]
    b.entry_time = "this_close"
    b.entry_setup = "1"
    b.setup_skip = "Combined(PositionSum(IIF(StratNum == @A, 1, 0))) > 0"
    trades = _both_frame(strategies, _hourly())
    (a_entry, a_exit, _), = trades["A"]
    decision_close = a_exit - pd.Timedelta(hours=1)  # the 23:00 bar whose close decides A's exit
    entries = {entry for entry, _, _ in trades["B"]}
    assert decision_close not in entries
    assert a_exit in entries  # the first close after the exit fill, A is out


def _both_frame(strategies, frame):
    from photontest.engine.rust.compare import compare_results
    reference = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    result = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    dates = pd.DatetimeIndex(frame.index.get_level_values(0).unique())
    at = lambda row: dates[int(row)] if row is not None and 0 <= int(row) < len(dates) else None
    return {r["strategy_name"]: [(at(t["entry_date"]), at(t["exit_date"]), t["symbol"]) for t in r["trades"]]
            for r in reference[:-1]}
