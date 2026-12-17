"""Small seeded engine corpus for rewind, session and core parity tests.

Each ``CorpusCase`` builds a small synthetic portfolio (6-12 symbols, 240-490
bars) whose run carries simulation state across many bars: open positions,
working orders, clock periods, symbol lifecycle marks, group caps and runtime
exposure gates. Later tests split, resume or re-run these cases and compare the
result with one uninterrupted ``run_backtest`` call. ``features`` lists the tags
a case exercises; when the corpus was written, each non-trivial tag was checked
to change the case's trades when the feature was switched off.

Invariants / gotchas:
- Data is a seeded numpy random walk per symbol (``np.random.default_rng``; no
  global seed), so ``build()`` is deterministic and cheap to call repeatedly.
- Frames are MultiIndex ``(date, symbol)`` with ``O/H/L/C/V`` columns. A symbol
  that is absent on a bar has no row there; the engine cache turns that into
  NaN cells in the dense matrices (late start, early end, gap then reappear).
  A held position on a NaN mark needs ``rt_source_lifecycle`` (carry) or
  ``liquidate_on_symbol_end`` (terminal end only); otherwise the run raises.
- ``build()`` returns fresh strategy objects, a fresh frame and a fresh options
  dict on every call, so a caller may mutate them without affecting the corpus.
- ``run_case`` returns what ``run_backtest`` returns: a dict for one strategy,
  otherwise a list of per-strategy dicts ending with ``PORTFOLIO``.
  ``result_items`` normalizes both to a list.
- Keep expressions on the vectorized path: ``MA`` rather than ``Avg`` and no
  offsets inside rolling-function arguments (``Lowest(L[1], 5)``). Those fall
  back to a per-bar Python evaluator, and a rolling function inside a runtime
  expression (``C > Highest(C[1], 3) or BarsHeld >= 8``) is quadratic in bars.

Not covered: target-position mode, weekly/monthly clocks, declared calendars
and named sessions, corporate actions and futures rolls, partial exits,
``qty_final``/``entry_score``, DataValueFile/``tf_data`` sources, and runtime
warnings emitted inside the bar loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

Build = Callable[[], tuple[list[Any], pd.DataFrame, dict[str, Any]]]


@dataclass(frozen=True)
class CorpusCase:
    name: str
    features: tuple[str, ...]
    build: Build
    initial_capital: float = 100_000.0


def run_case(case: CorpusCase) -> dict[str, Any] | list[dict[str, Any]]:
    strategies, frame, options = case.build()
    return run_backtest(strategies, frame, case.initial_capital, options)


def result_items(result: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(result) if isinstance(result, list) else [result]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _symbols(count: int) -> list[str]:
    return [f"S{index:02d}" for index in range(count)]


def _hourly_index(sessions: int, *, start: str = "2024-01-02") -> pd.DatetimeIndex:
    # End-labelled hourly bars, seven per weekday session (10:00 .. 16:00).
    days = pd.bdate_range(start, periods=sessions)
    hours = pd.to_timedelta(np.arange(10, 17), unit="h")
    return pd.DatetimeIndex([day + hour for day in days for hour in hours])


def _random_walk_frame(
    index: pd.DatetimeIndex,
    symbols: list[str],
    *,
    seed: int,
    vol: float = 0.015,
    absent: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """One seeded OHLCV random walk per symbol; ``absent`` masks drop rows."""
    rng = np.random.default_rng(seed)
    frames = []
    for position, symbol in enumerate(symbols):
        drift = 0.0006 if position % 2 == 0 else -0.0004
        steps = rng.normal(drift, vol, len(index))
        close = (20.0 + 10.0 * position) * np.exp(np.cumsum(steps))
        open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, vol / 4.0, len(index)))
        spread = np.abs(rng.normal(0.0, vol / 2.0, len(index)))
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        volume = rng.integers(20_000, 200_000, len(index)).astype(float)
        frame = pd.DataFrame(
            {"O": open_, "H": high, "L": low, "C": close, "V": volume},
            index=pd.MultiIndex.from_product([index, [symbol]], names=["date", "symbol"]),
        )
        if absent is not None and symbol in absent:
            frame = frame[~np.asarray(absent[symbol], dtype=bool)]
        frames.append(frame)
    return pd.concat(frames).sort_index()


def _lifecycle_masks(
    bars: int, symbols: list[str], *, gap: bool = True
) -> dict[str, np.ndarray]:
    """Absence masks: a late start, an early end and (optionally) a gap then reappear."""
    late, early, hole = (np.zeros(bars, dtype=bool) for _ in range(3))
    late[: bars // 4] = True
    early[(2 * bars) // 3 :] = True
    hole[bars // 3 : bars // 3 + bars // 10] = True
    masks = {symbols[1]: late, symbols[2]: early}
    if gap:
        masks[symbols[3]] = hole
    return masks


def _sparse_gaps(bars: int, *, seed: int, rate: float) -> np.ndarray:
    """Seeded scattered absences, as for a thinly traded symbol."""
    mask = np.random.default_rng(seed).random(bars) < rate
    mask[:5] = False
    return mask


def _realtest_options(**updates: Any) -> dict[str, Any]:
    options: dict[str, Any] = {
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "liquidate_on_end": True,
        "qty_round_step": 0,
    }
    options.update(updates)
    return options


def _hourly_options(**updates: Any) -> dict[str, Any]:
    return _realtest_options(
        timeframe="1h", bar_label="end", time_index_guard="off", **updates
    )


def _hourly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def _daily_turns_group_caps() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Turns with MaxPerTurn 1 competing for a shared StatsGroup position cap."""
    bars = 320
    symbols = _symbols(10)
    frame = _random_walk_frame(
        pd.bdate_range("2022-01-03", periods=bars), symbols, seed=101,
        absent=_lifecycle_masks(bars, symbols, gap=False),
    )
    strategies = [
        AdvancedStrategy(
            name="mr_long", side="long",
            entry_setup="C < C[1] and C[1] < C[2]", setup_score="-ROC(C, 5)",
            entry_time="next_open",
            exit_rule="C > C[1] or BarsHeld >= 8", exit_time="next_open",
            max_positions=3, max_per_turn=1, qty_type="percent", quantity=0.12,
        ),
        AdvancedStrategy(
            name="breakout_long", side="long",
            entry_setup="C > MA(C, 20)", setup_score="ROC(C, 20)",
            entry_stop="Highest(H, 5)",
            exit_rule="BarsHeld >= 12", exit_stop="FillPrice * 0.95",
            exit_limit="FillPrice * 1.08",
            max_positions=3, max_per_turn=1, qty_type="percent", quantity=0.12,
        ),
        AdvancedStrategy(
            name="fade_short", side="short",
            entry_setup="C > C[1] and C[1] > C[2]", setup_score="ROC(C, 3)",
            entry_limit="C * 1.005",
            exit_rule="C < C[1] and C[1] < C[2]", exit_stop="FillPrice * 1.04",
            max_positions=2, max_per_turn=1, qty_type="percent", quantity=0.1,
        ),
    ]
    options = _realtest_options(
        rt_selection_mode="turns",
        working_orders_mode="creation_time",
        liquidate_on_symbol_end=True,
        rt_group_caps=True,
        stats_groups=[
            {
                "name": "longs",
                "strategies": ["mr_long", "breakout_long"],
                "max_positions": 4,
                "max_new_positions": 2,
            }
        ],
    )
    return strategies, frame, options


def _daily_lifecycle_fill_time() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Long holds and resting limits through late, early-ending and gapped symbols."""
    bars = 260
    symbols = _symbols(8)
    frame = _random_walk_frame(
        pd.bdate_range("2022-03-01", periods=bars), symbols, seed=202,
        absent=_lifecycle_masks(bars, symbols),
    )
    # Category buckets 1, 2, 3 cycle over symbol position; MaxSameCat 1 binds.
    frame["bucket"] = [
        1.0 + symbols.index(symbol) % 3 for symbol in frame.index.get_level_values("symbol")
    ]
    strategies = [
        AdvancedStrategy(
            name="hold_long", side="long",
            entry_setup="C > MA(C, 10)", setup_score="ROC(C, 10)",
            entry_time="next_open", exit_rule="BarsHeld >= 40",
            category="bucket", max_same_cat=1,
            max_positions=4, qty_type="percent", quantity=0.15,
        ),
        AdvancedStrategy(
            name="dip_limit_long", side="long",
            entry_setup="C <= Lowest(C, 5)", entry_limit="C * 0.99",
            exit_rule="False", exit_limit="FillPrice * 1.05", exit_stop="FillPrice * 0.93",
            max_positions=3, qty_type="percent", quantity=0.1,
        ),
        AdvancedStrategy(
            name="pop_short", side="short",
            entry_setup="C >= Highest(C, 10)", entry_stop="L * 0.995",
            exit_rule="BarsHeld >= 6",
            max_positions=2, qty_type="percent", quantity=0.08,
        ),
    ]
    options = _realtest_options(
        rt_source_lifecycle=True,
    )
    return strategies, frame, options


def _hourly_carry_missing_symbol_end() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Carry-missing entry routing over scattered gaps, with symbol-end liquidation."""
    index = _hourly_index(60)
    symbols = _symbols(8)
    absent = _lifecycle_masks(len(index), symbols)
    absent[symbols[4]] = _sparse_gaps(len(index), seed=31, rate=0.08)
    absent[symbols[5]] = _sparse_gaps(len(index), seed=32, rate=0.08)
    # Two more mid-session terminal ends, chosen so positions are held there.
    for symbol, last in ((symbols[6], 300), (symbols[7], 351)):
        absent[symbol] = np.arange(len(index)) > last
    frame = _hourly_frame(
        _random_walk_frame(index, symbols, seed=303, vol=0.006, absent=absent)
    )
    strategies = [
        AdvancedStrategy(
            name="carry_limit", side="long",
            entry_setup="C <= Lowest(C, 6)", entry_limit="C * 0.998",
            allow_missing_bar=True,
            exit_rule="BarsHeld >= 10",
            max_positions=3, qty_type="percent", quantity=0.1,
        ),
        AdvancedStrategy(
            name="carry_stop", side="long",
            entry_setup="C > MA(C, 14)", entry_stop="Highest(H, 3)",
            allow_missing_bar=True,
            exit_rule="False", exit_stop="FillPrice * 0.985", exit_limit="FillPrice * 1.02",
            max_positions=3, qty_type="percent", quantity=0.1,
        ),
        AdvancedStrategy(
            name="carry_market_short", side="short",
            entry_setup="C < MA(C, 21) and C < C[1]", entry_time="next_open",
            allow_missing_bar=True, exit_rule="BarsHeld >= 30",
            max_positions=2, qty_type="percent", quantity=0.08,
        ),
    ]
    options = _hourly_options(
        rt_source_lifecycle=True,
        liquidate_on_symbol_end=True,
    )
    return strategies, frame, options


def _hourly_first_observed_daily_clocks() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Daily-clock sleeves on an hourly base with no calendar (first-observed clock)."""
    index = _hourly_index(70)
    symbols = _symbols(6)
    frame = _hourly_frame(_random_walk_frame(index, symbols, seed=404, vol=0.005))
    strategies = [
        AdvancedStrategy(
            name="daily_trend", side="long", decision_timeframe="1d",
            entry_setup="C > MA(C, 5)", setup_score="ROC(C, 5)", entry_time="next_open",
            exit_rule="C < MA(C, 5) or BarsHeld >= 6", exit_time="next_open",
            max_positions=2, max_per_turn=1, qty_type="percent", quantity=0.15,
        ),
        AdvancedStrategy(
            name="daily_limit", side="long", decision_timeframe="1d",
            entry_setup="C < C[1]", entry_limit="L * 0.997",
            exit_rule="BarsHeld >= 3",
            max_positions=2, qty_type="percent", quantity=0.1,
        ),
        AdvancedStrategy(
            name="hourly_short", side="short", decision_timeframe="1h",
            entry_setup="C >= Highest(C, 7)", entry_time="next_open",
            exit_rule="BarsHeld >= 9", exit_stop="FillPrice * 1.01",
            max_positions=2, max_per_turn=1, qty_type="percent", quantity=0.08,
        ),
        AdvancedStrategy(
            name="hourly_day_limit", side="long", decision_timeframe="1h",
            entry_setup="C < C[1] and C[1] < C[2]", entry_limit="C * 0.996",
            entry_time="intraday", entry_order_tif="day",
            exit_rule="BarsHeld >= 5",
            max_positions=2, max_per_turn=1, qty_type="percent", quantity=0.08,
        ),
        AdvancedStrategy(
            name="daily_tracker", side="long", decision_timeframe="1d", is_tracker=True,
            entry_setup="C > C[1]", entry_time="next_open", exit_rule="BarsHeld >= 2",
            max_positions=3, qty_type="percent", quantity=0.1,
        ),
    ]
    options = _hourly_options(
        rt_selection_mode="turns",
        working_orders_mode="creation_time",
    )
    return strategies, frame, options


def _daily_extern_skip_pyramid_costs() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Runtime cross-strategy gates, pyramiding, separate sleeves and lifetime costs."""
    symbols = _symbols(8)
    frame = _random_walk_frame(pd.bdate_range("2021-06-01", periods=240), symbols, seed=505)
    frame["funding_rate"] = 0.0002
    strategies = [
        AdvancedStrategy(
            name="leader", side="long",
            entry_setup="C > MA(C, 15)", setup_score="ROC(C, 15)", entry_time="next_open",
            setup_skip="Combined(PositionSum(side < 0, symbol)) > 0",
            exit_rule="C < MA(C, 15)", allow_pyramid=True, max_pyramid=2,
            max_positions=3, qty_type="percent", quantity=0.1, allocation=0.5,
            commission="if(IsExit, Sum(Shares * C * 0.0001, BarsHeld), 0.5)",
        ),
        AdvancedStrategy(
            name="follower", side="long",
            entry_setup="C < C[1]", entry_skip="Extern(@leader, Shares) > 0",
            setup_skip="NetExp > 0.6",
            entry_time="next_open", exit_rule="BarsHeld >= 5",
            max_positions=3, qty_type="percent", quantity=0.1, allocation=0.3,
        ),
        AdvancedStrategy(
            name="hedge_short", side="short",
            entry_setup="C < MA(C, 30)", entry_time="next_open",
            exit_rule="C > C[5] or BarsHeld >= 20",
            max_positions=2, qty_type="percent", quantity=0.1, allocation=0.2,
        ),
    ]
    options = _realtest_options(
        working_orders_mode="creation_time",
        shared_cash=False,
        allow_opposite_same_sym=True,
        fee_model="commission",
        accrue_funding=True,
    )
    return strategies, frame, options


def _daily_weekly_clock_runtime_warnings() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """A weekly clock on daily bars and a sizing formula that fails on some entries."""
    symbols = _symbols(7)
    frame = _random_walk_frame(pd.bdate_range("2022-01-03", periods=260), symbols, seed=606)
    strategies = [
        AdvancedStrategy(
            name="weekly_rotation", side="long", decision_timeframe="1w",
            entry_setup="C > MA(C, 4)", setup_score="ROC(C, 4)", entry_time="next_open",
            exit_rule="C < MA(C, 4) or BarsHeld >= 3", exit_time="next_open",
            max_positions=3, qty_type="percent", quantity=0.2,
        ),
        AdvancedStrategy(
            name="fragile_sizing", side="long",
            entry_setup="C < C[1]", entry_time="next_open", exit_rule="BarsHeld >= 4",
            quantity_expr="if(C > C[2], 1000 * pow(10, 400) + 0 * equity, 10)",  # inf; x/0 is 0
            max_positions=3, qty_type="shares", quantity=10,
        ),
    ]
    return strategies, frame, _realtest_options(working_orders_mode="creation_time")


CORPUS: tuple[CorpusCase, ...] = (
    CorpusCase(
        "daily_turns_group_caps",
        (
            "daily", "realtest_turns", "max_per_turn", "rt_group_caps",
            "liquidate_on_symbol_end", "symbol_late_start", "symbol_early_end",
            "market_next_open_entry", "stop_entry", "limit_entry",
            "working_orders_creation_time", "exit_rule", "exit_stop", "exit_limit",
            "bars_held_exit", "liquidate_on_end", "max_positions", "long", "short",
        ),
        _daily_turns_group_caps,
    ),
    CorpusCase(
        "daily_lifecycle_fill_time",
        (
            "daily", "working_orders_fill_time", "rt_source_lifecycle",
            "symbol_late_start", "symbol_early_end", "symbol_gap_reappear",
            "category_caps", "market_next_open_entry", "limit_entry", "stop_entry",
            "exit_limit", "exit_stop", "bars_held_exit", "long_holds",
            "liquidate_on_end", "max_positions", "long", "short",
        ),
        _daily_lifecycle_fill_time,
    ),
    CorpusCase(
        "hourly_carry_missing_symbol_end",
        (
            "hourly", "carry_missing", "rt_source_lifecycle", "liquidate_on_symbol_end",
            "symbol_late_start", "symbol_early_end", "symbol_gap_reappear",
            "working_orders_fill_time", "market_next_open_entry", "limit_entry",
            "stop_entry", "exit_stop", "exit_limit", "bars_held_exit", "long_holds",
            "liquidate_on_end", "max_positions", "long", "short",
        ),
        _hourly_carry_missing_symbol_end,
    ),
    CorpusCase(
        "hourly_first_observed_daily_clocks",
        (
            "hourly", "mixed_clocks", "first_observed_daily_clock", "realtest_turns",
            "max_per_turn", "working_orders_creation_time", "day_tif_orders",
            "market_next_open_entry", "limit_entry", "exit_rule", "exit_stop",
            "bars_held_exit", "tracker", "liquidate_on_end", "max_positions",
            "long", "short",
        ),
        _hourly_first_observed_daily_clocks,
    ),
    CorpusCase(
        "daily_extern_skip_pyramid_costs",
        (
            "daily", "extern_shares", "runtime_setup_skip_netexp",
            "runtime_setup_skip_combined_positionsum", "pyramiding",
            "strategy_allocation", "commission_formula", "funding_accrual",
            "opposite_same_symbol", "working_orders_creation_time",
            "market_next_open_entry", "exit_rule", "bars_held_exit", "long_holds",
            "liquidate_on_end", "max_positions", "long", "short",
        ),
        _daily_extern_skip_pyramid_costs,
    ),
    CorpusCase(
        "daily_weekly_clock_runtime_warnings",
        (
            "daily", "weekly_clock", "runtime_warnings", "market_next_open_entry",
            "exit_rule", "bars_held_exit", "liquidate_on_end", "max_positions", "long",
        ),
        _daily_weekly_clock_runtime_warnings,
    ),
)


def _calendar_holding_dates() -> tuple[list[Any], pd.DataFrame, dict[str, Any]]:
    """Calendar ages across weekends/a holiday, including retained partial-exit dates."""
    from photontest.normalize import normalize_expression

    dates = pd.DatetimeIndex([
        "2024-08-26", "2024-08-27", "2024-08-28", "2024-08-29", "2024-08-30",
        "2024-09-03", "2024-09-04", "2024-09-05", "2024-09-06", "2024-09-09",
        "2024-09-10", "2024-09-11", "2024-09-12", "2024-09-13", "2024-09-16",
        "2024-09-17", "2024-09-18", "2024-09-19", "2024-09-20",
    ])
    frame = _random_walk_frame(dates, _symbols(6), seed=704)
    age = normalize_expression("Days(EntryDate,BarDate)", source="realtest")
    strategies = [
        AdvancedStrategy(
            name="calendar_next_open", side="long", entry_setup="C > 0", entry_time="next_open",
            exit_rule=f"{age} >= 3", exit_time="this_close",
            qty_type="shares", quantity=10, max_positions=2,
        ),
        AdvancedStrategy(
            name="calendar_partial", side="long", entry_setup="C > 0", entry_time="this_close",
            exit_rule=f"{age} >= 4", exit_time="this_close",
            exit_qty="if(exit_num == 0, 0.33, 1)",
            qty_type="shares", quantity=10, max_positions=2,
        ),
    ]
    return strategies, frame, _realtest_options(liquidate_on_end=False)


CORPUS += (CorpusCase(
    "calendar_holding_dates",
    ("daily", "calendar_holding_days", "entry_date", "holiday_gap", "partial_exit",
     "market_next_open_entry", "exit_rule", "max_positions", "long"),
    _calendar_holding_dates,
    initial_capital=10_000.,
),)


def _realtest_statistics(scope: str):
    from photontest.engine.core.corpus import realtest_statistics_case

    strategies, frame, options, _ = realtest_statistics_case(0, scope)
    return strategies, frame, {**options, 'bar_core': 'auto'}


CORPUS += tuple(CorpusCase(
    f'realtest_statistics_{scope}',
    ('daily', 'source_statistics', scope, 'partial_exit', 'accounting'),
    lambda scope=scope: _realtest_statistics(scope),
    initial_capital=10_000.,
) for scope in ('own', 'extern', 'combined', 'previous'))


def _realtest_intraday_winamt(scope: str):
    from photontest.engine.core.corpus import realtest_intraday_winamt_case

    strategies, frame, options, _ = realtest_intraday_winamt_case(0, scope)
    return strategies, frame, {**options, 'bar_core': 'auto'}


CORPUS += tuple(CorpusCase(
    f'realtest_intraday_winamt_{scope}',
    ('intraday', 'source_statistics', scope, 'mixed_clock', 'closed_pieces'),
    lambda scope=scope: _realtest_intraday_winamt(scope),
    initial_capital=10_000.,
) for scope in ('own', 'extern', 'combined'))


SETUP_OFFSET_FAMILIES = ('daily', 'next_open', 'hourly', 'zero', 'count', 'gap')


def setup_offset_case(seed=0, family='daily'):
    """Imported PercentRankN expression operands, runtime Extern gates and historical offsets."""
    from photontest.normalize import normalize_expression

    rng = np.random.default_rng(150000 + seed)
    dates = (pd.date_range('2024-01-02', periods=36, freq='h') if family == 'hourly'
             else pd.bdate_range('2024-01-02', periods=36))
    frames = []
    for j, symbol in enumerate(('AAA', 'BBB')):
        close = 20 + j * 10 + rng.normal(0, .6, len(dates)).cumsum()
        frame = pd.DataFrame({'O': close, 'H': close + 1, 'L': close - 1, 'C': close,
                              'V': 10000., 'Lookback': np.where(np.arange(len(dates)) % 3, 1., 2.),
                              'Always': 1.},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=['date', 'symbol']))
        if family == 'gap' and j == 1:
            frame = frame.drop(frame.index[15:17])
        frames.append(frame)
    frame = pd.concat(frames).sort_index()
    offset = '0' if family == 'zero' else ('Lookback' if family == 'count' else '1')
    rank = normalize_expression(
        f'PercentRankN(40, BBTop(5,1)-BBBot(5,1), 7)[{offset}]', source='realtest')
    strategies = [AdvancedStrategy(name='Main', side='long',
        entry_setup=f'C > 0 and BBTop(5,1)-BBBot(5,1) < {rank} and (Extern(@Idle, Shares == 0) or Always)',
        entry_time='next_open' if family == 'next_open' else 'this_close',
        exit_rule='BarsHeld >= 2', exit_time='this_close', qty_type='shares', quantity=2.,
        max_positions=2),
        AdvancedStrategy(name='Idle', side='short', entry_setup='C > 0', entry_time='this_close',
            exit_rule='BarsHeld >= 3', exit_time='this_close', qty_type='shares', quantity=1.,
            max_positions=1)]
    options = _realtest_options(bar_core='off', rt_selection_mode='turns', rt_source_lifecycle=True,
                               use_available_bars=True, allow_opposite_same_sym=True)
    if family == 'hourly':
        frame.attrs.update(timeframe='1h', bar_label='end')
        options.update(timeframe='1h', bar_label='end', time_index_guard='off')
    return strategies, frame, options, 10000.


def _setup_offset_corpus(family):
    strategies, frame, options, _ = setup_offset_case(0, family)
    return strategies, frame, {**options, 'bar_core': 'auto'}


CORPUS += tuple(CorpusCase(
    f'entry_setup_offset_{family}',
    ('entry_setup_offset_operand', 'runtime_entry_setup', 'extern_shares', family),
    lambda family=family: _setup_offset_corpus(family), initial_capital=10000.,
) for family in SETUP_OFFSET_FAMILIES)
