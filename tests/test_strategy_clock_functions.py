"""DSL functions on a weekly strategy clock match the same functions on weekly bars.

Oracle: the same strategy run as an ordinary daily-bar strategy on a frame
pre-aggregated to weekly bars (open first, high max, low min, close last,
volume sum, stamped on the last trading day of the week). Both runs trade at
the weekly close, so trades must agree exactly, dates included.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.expression_preparation import prepare_expressions
from photontest.engine.rt_funcs import beta_2d, percentrankn_2d, rankn_2d
from photontest.engine.run import run_backtest
from photontest.shared_cache import SharedDataCache

_SYMBOLS = ("AAA", "BBB", "CCC", "DDD")


def _daily(weeks: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2020-01-06", periods=5 * weeks)
    frames = []
    for symbol in _SYMBOLS:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, len(dates)))
        spread = np.abs(rng.normal(0, 0.004, len(dates)))
        frames.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "O": open_,
            "H": np.maximum(open_, close) * (1 + spread), "L": np.minimum(open_, close) * (1 - spread),
            "C": close, "V": rng.integers(100, 10_000, len(dates)).astype(float),
        }))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _weekly(daily: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for symbol, rows in daily.groupby(level="symbol"):
        rows = rows.droplevel("symbol")
        bars = rows.resample("W-FRI").agg({"O": "first", "H": "max", "L": "min", "C": "last", "V": "sum"})
        bars.index = pd.DatetimeIndex(rows.index.to_series().resample("W-FRI").last().to_numpy(), name="date")
        frames.append(bars.assign(symbol=symbol).reset_index().set_index(["date", "symbol"]))
    return pd.concat(frames).sort_index()


_DAILY = _daily()
_WEEKLY = _weekly(_DAILY)


def _trades(result) -> list[tuple]:
    rows = []
    for item in result if isinstance(result, list) else [result]:
        if item.get("strategy_name") == "PORTFOLIO":
            continue
        dates = item["bar_dates"]
        for trade in item.get("trades", []):
            rows.append((
                item["strategy_name"], pd.Timestamp(dates[int(trade["entry_date"])]).date(),
                trade["symbol"], pd.Timestamp(dates[int(trade["exit_date"])]).date(), round(float(trade["pnl"]), 6),
            ))
    return sorted(rows)


def _run(frame: pd.DataFrame, clock: dict, **fields) -> list[tuple]:
    base = dict(side="long", entry_setup="C > O", exit_rule="bars_held >= 1", entry_time="this_close",
                exit_time="this_close", max_positions=4, qty_type="shares", quantity=5)
    strategies = fields.pop("strategies", None)
    if strategies is None:
        strategies = [dict(name="s", **{**base, **fields})]
    else:
        strategies = [dict(**{**base, **item}) for item in strategies]
    return _trades(run_backtest([AdvancedStrategy(**item, **clock) for item in strategies], frame))


def _weekly_and_oracle(**fields) -> tuple[list[tuple], list[tuple]]:
    return _run(_DAILY, {"bar_size": "weekly"}, **dict(fields)), _run(_WEEKLY, {}, **dict(fields))


# (value expression, condition) for functions that used to fail on the weekly clock.
_NEWLY_SUPPORTED = {
    "BBTOP": ("BBTOP(5, 2)", "C > BBTOP(5, 2)[1] * 0.97"),
    "BBMID": ("BBMID(5)", "C > BBMID(5, 2)"),
    "BBBOT": ("BBBOT(5, 2)", "C < BBBOT(5, 2) * 1.03"),
    "BBPct": ("BBPct(5, 2)", "BBPct(5, 2) > 0.5"),
    "BBWidth": ("BBWidth(5, 2)", "BBWidth(5, 2) > BBWidth(5, 2)[1]"),
    "WILLR": ("WILLR(5)", "WILLR(5) > -50"),
    "CMO": ("CMO(5)", "CMO(5) > 0"),
    "TSI": ("TSI(6, 3)", "TSI(6, 3) > 0"),
    "TRIX": ("TRIX(4)", "TRIX(4) > 0"),
    "PPO": ("PPO(3, 6)", "PPO(3, 6) > 0"),
    "UO": ("UO(3, 5, 7)", "UO(3, 5, 7) > 50"),
    "EOM": ("EOM(5)", "EOM(5) > 0"),
    "VO": ("VO(3, 6)", "VO(3, 6) > 0"),
    "ChaikinOsc": ("ChaikinOsc(3, 6)", "ChaikinOsc(3, 6) > 0"),
    "PVT": ("PVT()", "PVT() > PVT()[1]"),
    "PDI": ("PDI(5) - MDI(5)", "PDI(5) > MDI(5)"),
    "Correl": ("Correl(C, O, 5)", "Correl(C, O, 5) > 0.5"),
    "CorrelExpr": ("Correl(C - O, V, 5)", "Correl(C - O, V, 5) > 0"),
    "PercentRank": ("PercentRank(C, 8)", "PercentRank(C, 8) > 50"),
    "Beta": ("Beta(C, O, 5)", "Beta(C, O, 5) > 0.5"),
    "BetaExpr": ("Beta(C / C[1], O / O[1], 5)", "Beta(C / C[1], O / O[1], 5) > 0.5"),
    "Spearman": ("Spearman(C, O, 5)", "Spearman(C, O, 5) > 0.5"),
    "StdErrPair": ("StdErr(C, O, 5)", "StdErr(C, O, 5) > StdErr(C, O, 5)[1]"),
    "RankN": ("RankN(2, C, 5)", "C > RankN(2, C, 5)"),
    "PercentRankN": ("PercentRankN(50, C, 8)", "C > PercentRankN(50, C, 8)"),
}
# The base clock evaluates these helpers only where analyze_portfolio hoists them.
_HOISTED_ONLY = {"CorrelExpr", "BetaExpr", "RankN", "PercentRankN"}


@pytest.mark.parametrize("name", sorted(_NEWLY_SUPPORTED))
def test_weekly_entry_setup_and_setup_score_match_weekly_bars(name):
    value, condition = _NEWLY_SUPPORTED[name]

    weekly, oracle = _weekly_and_oracle(entry_setup=f"C > O and ({condition})")
    assert weekly and weekly == oracle
    weekly, oracle = _weekly_and_oracle(max_positions=1, setup_score=value)
    assert weekly and weekly == oracle


@pytest.mark.parametrize("name", sorted(_NEWLY_SUPPORTED))
def test_weekly_entry_skip_matches_the_negated_setup_on_weekly_bars(name):
    _value, condition = _NEWLY_SUPPORTED[name]

    weekly = _run(_DAILY, {"bar_size": "weekly"}, entry_skip=condition)
    oracle = _run(_WEEKLY, {}, entry_setup=f"C > O and not ({condition})")
    assert weekly and weekly == oracle


@pytest.mark.parametrize("name", sorted(set(_NEWLY_SUPPORTED) - _HOISTED_ONLY))
def test_weekly_strategy_score_matches_weekly_bars(name):
    value, _condition = _NEWLY_SUPPORTED[name]
    # 600 shares of a ~100 stock: only one of the two strategies can fill each week.
    competing = [
        dict(name="a", max_positions=1, quantity=600, strategy_score=value),
        dict(name="b", max_positions=1, quantity=600, strategy_score="0"),
    ]

    weekly, oracle = _weekly_and_oracle(strategies=competing)
    assert weekly and weekly == oracle
    assert {row[0] for row in weekly} == {"a", "b"}


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("RankN(2, C, 5)", lambda c, o: rankn_2d(c, rank=2.0, window=5)),
        ("PercentRankN(50, C, 8)", lambda c, o: percentrankn_2d(c, pctl=50.0, window=8)),
        ("Beta(C / C[1], O / O[1], 5)", lambda c, o: beta_2d(
            c / np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]]),
            o / np.vstack([np.full((1, o.shape[1]), np.nan), o[:-1]]), window=5)),
    ],
)
def test_weekly_strategy_score_helpers_equal_the_kernel_on_weekly_bars(expression, expected):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > O", exit_rule="0",
                                strategy_score=expression, bar_size="weekly")
    cache = SharedDataCache.from_df(_DAILY, dtype="float64")
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    name = prepared.strategies[0].strategy_score
    decision_rows = np.flatnonzero(prepared.strategy_clock_plan[0].decision_mask)
    weekly_close = _WEEKLY["C"].unstack("symbol").to_numpy()
    weekly_open = _WEEKLY["O"].unstack("symbol").to_numpy()

    want = np.asarray(expected(weekly_close, weekly_open), dtype=np.float32)
    got = prepared.generated_matrices[name][decision_rows]
    np.testing.assert_array_equal(got, want[: len(decision_rows)])
    assert np.isfinite(got).sum() > len(decision_rows)


@pytest.mark.parametrize("name", ["SessionOpen", "SessionHigh", "SessionLow", "SessionVWAP"])
@pytest.mark.parametrize("bar_size", ["weekly", "monthly"])
def test_session_values_on_multi_session_clock_fail_with_a_reason(name, bar_size):
    with pytest.raises(ValueError, match=f"{name} cannot be evaluated on the {bar_size} strategy clock: "
                                         f"a {bar_size} bar spans several sessions"):
        _run(_DAILY, {"bar_size": bar_size}, entry_skip=f"C > {name}")


def test_unsupported_bars_since_form_names_the_authored_function():
    with pytest.raises(ValueError, match="BarsSince needs the Rust core"):  # W18: the Python engine's reason
        _run(_DAILY, {"bar_size": "weekly"}, entry_setup="BarsSince(C < O, 6) >= 1")


# The former SharedIndicatorCache seeded these differently from compute_indicators (the
# base path), so their first weekly values used to differ from weekly bars.
_BASE_BUILDER_FAMILIES = {
    "RSI": ("RSI(C, 5)", "RSI(C, 5) > 50"),
    "ADX": ("ADX(5)", "ADX(5) > 20"),
    "NATR": ("NATR(5)", "NATR(5) > 1"),
    "Median": ("Median(C, 5)", "C > Median(C, 5)"),
    "DCTOP": ("DCTOP(5)", "C > DCMID(5)"),
    "DCBOT": ("DCBOT(5)", "C > DCBOT(5) * 1.02"),
    "KCTOP": ("KCTOP(5, 2)", "C > KCMID(5, 2)"),
    # First clock bar: MA(V*C, 5) equals V*C, so the comparison is a tie that
    # float32 rounding of the indicator must not break.
    "MADollar": ("MA(V*C, 5)", "V*C > MA(V*C, 5)"),
}


@pytest.mark.parametrize("name", sorted(_BASE_BUILDER_FAMILIES))
def test_weekly_indicator_warmup_matches_weekly_bars(name):
    value, condition = _BASE_BUILDER_FAMILIES[name]

    weekly, oracle = _weekly_and_oracle(entry_setup=f"C > O and ({condition})")
    assert weekly and weekly == oracle
    weekly, oracle = _weekly_and_oracle(max_positions=1, setup_score=value)
    assert weekly and weekly == oracle
    # Against the negated setup: the base path's own runtime EntrySkip breaks
    # the MA(V*C) first-bar tie the other way from its compiled EntrySetup.
    weekly = _run(_DAILY, {"bar_size": "weekly"}, entry_skip=condition)
    assert weekly == _run(_WEEKLY, {}, entry_setup=f"C > O and not ({condition})")
    competing = [
        dict(name="a", max_positions=1, quantity=600, strategy_score=value),
        dict(name="b", max_positions=1, quantity=600, strategy_score="0"),
    ]
    weekly, oracle = _weekly_and_oracle(strategies=competing)
    assert weekly and weekly == oracle


# RealTest: a non-daily bar's BarDate is "the closing date of the bar"; the other
# calendar values describe that same day.
_CALENDAR_CONDITIONS = [
    "DayOfWeek >= 5",
    "EndOfMonth",
    "NthOfMonth(1)",
    "BarDate % 100 > 15",
    "DateMonth % 2 == 0",
    "EndOfWeek and DayOfWeek == 5",
]


@pytest.mark.parametrize("condition", _CALENDAR_CONDITIONS)
def test_weekly_calendar_values_describe_the_closing_day(condition):
    weekly, oracle = _weekly_and_oracle(entry_setup=f"C > O and ({condition})")
    assert weekly == oracle
    assert weekly or condition == "NthOfMonth(1)" and not oracle


@pytest.mark.parametrize("bar_size", ["weekly", "monthly"])
@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("BarDate", lambda day: day.year * 10000 + day.month * 100 + day.day),
        ("DayOfWeek", lambda day: day.day_of_week + 1),
        ("DateMonth", lambda day: day.month),
    ],
)
def test_clock_calendar_values_equal_the_decision_day(bar_size, field, expected):
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > O", exit_rule="0",
                                setup_score=field, bar_size=bar_size)
    cache = SharedDataCache.from_df(_DAILY, dtype="float64")
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    decision_rows = np.flatnonzero(prepared.strategy_clock_plan[0].decision_mask)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][decision_rows, 0]
    days = pd.DatetimeIndex(_DAILY.index.get_level_values("date").unique())[decision_rows]

    assert values.tolist() == [float(expected(day)) for day in days]


@pytest.mark.parametrize("condition", ["C > O", "C > MA(C, 3) and O < H"])
def test_weekly_symbol_listing_mid_week_aggregates_its_observed_days(condition):
    dates = _DAILY.index.get_level_values("date").unique()
    # BBB lists on the Wednesday of the third week.
    daily = _DAILY.drop([(day, "BBB") for day in dates[:12]])

    weekly = _run(daily, {"bar_size": "weekly"}, entry_setup=f"C > O and ({condition})")
    oracle = _run(_weekly(daily), {}, entry_setup=f"C > O and ({condition})")
    assert weekly == oracle
    assert any(row[2] == "BBB" and row[1] < pd.Timestamp("2020-02-01").date() for row in weekly)
    assert _run(daily, {"bar_size": "monthly"}, entry_setup=f"C > O and ({condition})")


@pytest.mark.parametrize(("tags", "record_day", "expected_week"), [
    ("#DataValueFile", "2020-01-17", 1),  # Friday close of week 1: exact
    ("#DataValueFile", "2020-01-15", None),  # mid-week, no alignment: dropped
    ("#DataValueFile #DVFAlign", "2020-01-15", 1),  # aligned to the bar closing after it
    ("#DataValueFile #DVFAlign", "2020-01-20", 2),  # a Monday never reaches the prior week
])
def test_weekly_value_file_records_key_on_the_closing_day(tmp_path, tags, record_day, expected_week):
    path = tmp_path / "values.csv"
    path.write_text(f"Date,Symbol,Score\n{record_day},AAA,7\n")
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > O", exit_rule="0",
                                setup_score="Score", bar_size="weekly")
    options = {"timeframe": "1d", "data_definitions": {
        "Score": {"expression": tags, "bar_size": "weekly", "value_file": str(path)},
    }}
    prepared = prepare_expressions([strategy], {}, SharedDataCache.from_df(_DAILY, dtype="float64"),
                                   options=options)
    decision_rows = np.flatnonzero(prepared.strategy_clock_plan[0].decision_mask)
    values = prepared.generated_matrices[prepared.strategies[0].setup_score][decision_rows[:4], 0]

    expected = [np.nan] * 4
    if expected_week is not None:
        expected[expected_week] = 7.0
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize(("clock", "record_day", "closing_day"), [
    ("weekly", "2020-01-15", "2020-01-17"),
    ("monthly", "2020-02-12", "2020-02-28"),
])
def test_photon_period_value_file_trades_at_its_next_close(tmp_path, clock, record_day, closing_day):
    path = tmp_path / "values.csv"
    path.write_text(f"Date,Symbol,Score\n{record_day},AAA,7\n")
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="Score == 7", exit_rule="bars_held >= 1",
                                entry_time="this_close", exit_time="this_close", qty_type="shares", quantity=1, bar_size=clock)
    result = run_backtest([strategy], _DAILY, options={"timeframe": "1d", "data_definitions": {
        "Score": {"expression": "#DataValueFile #DVFAlign", "bar_size": clock, "value_file": str(path)},
    }})
    trades = _trades(result)
    assert len(trades) == 1
    assert trades[0][1] == pd.Timestamp(closing_day).date()
    assert trades[0][2] == "AAA"
