"""One slower clock read from another, a daily time word, DailySetup and a Session of the whole day: Rust trades as the plain loop."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")
DAY = {"decision_timeframe": "1d"}
FOUR = {"decision_timeframe": "4h"}


def _hours(gaps, days=60):
    rng = np.random.default_rng(3 + gaps)
    index, frames = pd.date_range("2024-01-20", periods=24 * days, freq="h"), []
    for k, symbol in enumerate(("AAAUSDT", "BBBUSDT", "BTCUSDT")):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(index))))
        opens = np.r_[close[0], close[:-1]]
        bars = pd.DataFrame({"date": index, "symbol": symbol, "O": opens, "H": np.maximum(opens, close) * 1.003,
                             "L": np.minimum(opens, close) * 0.997, "C": close, "V": 1e6 * np.exp(rng.normal(0, 0.3, len(index)))})
        if gaps and k < 2:  # missing bars and a late listing
            bars = bars[rng.random(len(bars)) > 0.06].iloc[k * 130:]
        frames.append(bars)
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def _same(strategy, frame, **options):
    found = []
    for core in ({"core": "python", "bar_core": "off"}, {"core": "rust_only"}):
        result = run_backtest(strategy, frame, 100_000.0, {**options, **core})
        found.append([(t["symbol"], t["entry_date"], t["exit_date"], round(t["shares"], 4)) for t in result["trades"]])
    assert found[0] == found[1] and found[0]


@pytest.mark.parametrize("gaps", [0, 1])
@pytest.mark.parametrize("fields", [
    dict(FOUR, entry_setup="C > Extern(~Daily, MA(C, 5)) and C > C[1]", exit_rule="C < Extern(~Daily, C[1])"),
    dict(FOUR, entry_setup="Extern(~Daily, DayOfWeek) <= 3 and Extern(~Daily, ROC(C, 2)) > 0"),
    dict(FOUR, entry_setup="C > MA(C, 3)", daily_setup="RSI(3) > 50"),
    dict(DAY, entry_setup="C > MA(C, 3)", daily_setup="C > C[1]"),
    dict(DAY, entry_setup="Cross(C, MA(C, 3)) or CountTrue(C > C[1], 5) >= 4", exit_rule="HighestBars(H, 5) >= 3 or BarsHeld >= 4"),
    dict(DAY, entry_setup="C >= DCTop(4) or C > Median(C, 5)", exit_rule="TrueInRow(C < C[1], 4) >= 2 or BarsHeld >= 4"),
    dict(entry_setup="Extern(~Daily, MACDH(3, 6, 4)) > 0 and Extern(~h4, LowestBars(L, 6)) <= 1"),
    dict(entry_setup="Extern(~Daily, Hour) == 0 and Hour == 7"),
], ids=lambda fields: fields["entry_setup"][:30])
def test_both_engines_trade_the_same(fields, gaps):
    _same(AdvancedStrategy(**{"name": "s", "side": "long", "quantity": 1, "qty_type": "shares", "max_positions": 2,
                              "exit_rule": "BarsHeld >= 2", **fields}), _hours(gaps), timeframe="1h")


@pytest.mark.parametrize("formula, by_hand", [
    ("Slope(C, 3)", lambda closes: (closes[-1] - closes[-3]) / 2),
    ("Median(C, 3)", lambda closes: sorted(closes[-3:])[1]),
    ("CountTrue(C > C[1], 3)", lambda closes: sum(late > early for early, late in zip(closes[-4:], closes[-3:]))),
])
def test_a_daily_window_counts_the_stocks_own_days(formula, by_hand):
    """AAA misses two whole days: the window reaches over them. The size of a buy shows the value of the last finished day."""
    frame = _hours(0)
    days = frame.index.get_level_values(0).normalize()
    missing = (frame.index.get_level_values(1) == "AAAUSDT") & (days >= "2024-02-10") & (days <= "2024-02-11")
    frame = frame[~missing]
    frame.attrs.update(timeframe="1h", bar_label="start")
    trades = run_backtest(AdvancedStrategy(name="s", side="long", qty_type="shares", quantity_expr=f"1000 + 10 * {formula}", symbols=["AAAUSDT"],
                                           entry_setup="C > 0", exit_rule="BarsHeld >= 1", **DAY), frame, 1e9, {"timeframe": "1h", "core": "rust_only"})["trades"]
    dates, bars = frame.index.levels[0], frame.xs("AAAUSDT", level=1).C
    closes = bars.groupby(bars.index.normalize()).last()
    sizes = {dates[t["entry_date"]]: t["shares"] for t in trades}
    for day in ("2024-02-13", "2024-02-14", "2024-02-15"):
        assert sizes[pd.Timestamp(day)] == pytest.approx(1000 + 10 * by_hand(list(closes[:pd.Timestamp(day) - pd.Timedelta(days=1)])), abs=0.01)


@pytest.mark.parametrize("word", ["Hour == 5", "BarTime == 500", "BarDate == 20240212", "Extern(~Daily, C > MA(C, 5)) and Hour == 6"])
def test_a_session_of_the_whole_day_changes_nothing(word):
    fields = dict(name="s", side="long", quantity=1, qty_type="shares", max_positions=2, exit_rule="BarsHeld >= 2", entry_setup=word)
    options = {"timeframe": "1h", "sessions": {"utc": "0:00 - 24:00"}}
    _same(AdvancedStrategy(session="utc", **fields), _hours(1), **options)
    with_it, without = (run_backtest(AdvancedStrategy(**fields, **more), _hours(1), 100_000.0, {**options, "core": "rust_only"})["trades"]
                        for more in ({"session": "utc"}, {}))
    assert [t["entry_date"] for t in with_it] == [t["entry_date"] for t in without]
