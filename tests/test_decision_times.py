"""Decision times of a weights book (``slot=t.times(...)``) and coarser finished bars (``bars.tf``) on minute bars:
which bar decides and fills, session edges, what is refused, and that a rule reading a later bar is always caught.
Synthetic minute bars on the XNYS calendar; 2026-11-27 is a half day (close 13:00)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import causal_check, columns
from photontest import tree as t
from photontest.causal_check import CausalCheckError
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.feature_providers import FeatureProviderError, load_feature_providers, normalize_feature_provider_specs

ZONE = "America/New_York"
CLOCK = {"timeframe": "1m", "calendar": "XNYS", "bar_label": "start", "timezone": ZONE}
DAYS = ("2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30", "2026-12-01")
HALF = "2026-11-27"
SELF = "tests.test_decision_times"


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: a user names no core."""


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, SELF)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())
    causal_check._PASSED.clear()


def minutes(days=DAYS, symbols=("AAA", "BBB"), seed=1, size=1):
    """Random-walk bars of ``size`` minutes, start-labelled, with a gap at each open."""
    rng, rows = np.random.default_rng(seed), []
    for symbol in symbols:
        price = 100.0
        for day in days:
            n = (210 if day == HALF else 390) // size
            index = pd.date_range(f"{day} 09:30", periods=n, freq=f"{size}min", tz=ZONE)
            close = price * np.exp(rng.normal(0, 0.01) + np.cumsum(rng.normal(0, 0.0008, n)))
            open_ = np.r_[close[0] * np.exp(rng.normal(0, 0.0008)), close[:-1]]
            frame = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.0003,
                                  "L": np.minimum(open_, close) * 0.9997, "C": close, "V": 1000.0}, index=index)
            rows.append(frame.assign(symbol=symbol))
            price = close[-1]
    out = pd.concat(rows).rename_axis("date").reset_index().set_index(["date", "symbol"]).sort_index()
    out.attrs["timeframe"] = f"{size}m"
    return out


def without(frame, symbol, start, end=None):
    """``frame`` without ``symbol``'s bars labelled ``start`` to ``end``."""
    at, names = frame.index.get_level_values(0), frame.index.get_level_values(1)
    lo, hi = pd.Timestamp(start, tz=ZONE), pd.Timestamp(end or start, tz=ZONE)
    out = frame[~((names == symbol) & (at >= lo) & (at <= hi))]
    out.attrs.update(frame.attrs)
    return out


def table(book, frame, part="book", **options):
    """The target table of ``part`` as the engine gets it."""
    from photontest.engine.rust.spec import _feature_provider_outputs

    sleeve = pt.weights("Core", book, trackers=True, causal_check=options.pop("causal_check", None))
    made = _feature_provider_outputs(frame, sleeve.strategies,
                                     {**CLOCK, **options, "feature_providers": sleeve.columns})
    return pd.DataFrame(made["outputs"][f"Core_{part}_open"], index=made["dates"], columns=made["symbols"])


def said(series, day):
    """{clock time of the bar's label: weight} of the rows of ``day`` that say something other than zero."""
    rows = series[str(day)].dropna()
    return {stamp.strftime("%H:%M"): value for stamp, value in rows[rows != 0].items()}


def run(sleeve, frame, **options):
    result = pt.run_backtest_advanced_fast(sleeve, frame, initial_capital=1e6, options={**CLOCK, **options})
    rows = result if isinstance(result, list) else [result]
    assert all(row["core_path"] == "rust" for row in rows)
    whole = next((row for row in rows if row.get("strategy_name") == "PORTFOLIO"), rows[0])
    fills = pd.DataFrame(whole["target"]["external_fills"])
    if len(fills):
        fills["time"] = pd.DatetimeIndex(whole["bar_dates"])[fills["bar_index"].to_numpy()]
        if fills["time"].dt.tz is None:
            fills["time"] = fills["time"].dt.tz_localize(ZONE)
    return rows, fills


# --- leaves ----------------------------------------------------------------------------------------------------------


def half(bars, size=0.5):
    return bars.C * 0 + size


def clock_time(bars):
    """The bar's own label as a weight (10:34 is 0.1034): a table shows which bar decided."""
    stamp = bars.C.index.hour * 100 + bars.C.index.minute
    return pd.DataFrame(np.repeat(np.asarray(stamp / 1e4)[:, None], bars.C.shape[1], 1), bars.C.index, bars.C.columns)


def up(bars, size=0.4):
    """Long after an up bar, short after a down one, on whatever bars it gets."""
    return (bars.C > bars.O).astype(float) * 2 * size - size


def up_5m(bars):
    return bars.tf("5m", up, size=0.4)


def band(bars, lookback=3):
    return bars.tf("1h", lambda h: (h.C > h.C.rolling(lookback).mean()) * 0.5)


def gap(bars):
    """Against the opening gap: today's first open against the last finished day's close."""
    opened = bars.O.groupby(bars.O.index.normalize()).transform("first")
    return np.sign(bars.tf("1d", lambda d: d.C) - opened).fillna(0.0) * 0.3


OPENING = t.times("09:31", "every 5m 09:35-11:15", flat="11:20")


def opening_book():
    return t.book(t.node("open_moves", t.leaf(gap, warmup=2 * 390), t.leaf(up_5m, warmup=10), slot=OPENING))


# --- when a part trades ----------------------------------------------------------------------------------------------


def test_each_time_reads_bars_finished_by_then_and_fills_at_the_next_open():
    book = t.book(t.node("clock", t.leaf(clock_time), slot=OPENING))
    weights = table(book, minutes())["AAA"]
    expected = {"09:30": 0.0930} | {f"{at.hour:02d}:{at.minute:02d}": (at.hour * 100 + at.minute) / 1e4
                                   for at in pd.date_range("2026-01-01 09:34", "2026-01-01 11:14", freq="5min")}
    for day in DAYS:
        assert said(weights, day) == pytest.approx(expected)
        assert (weights[day].between_time("11:19", "16:00") == 0).all()  # every row from the flat time on says zero
        assert weights[day].between_time("09:31", "09:33").isna().all()  # no decision: the position is held

    _rows, fills = run(pt.weights("Core", book), minutes())
    assert set(fills["time"].dt.strftime("%H:%M")) == {"09:31", "11:20"} | {
        at.strftime("%H:%M") for at in pd.date_range("2026-01-01 09:35", "2026-01-01 11:15", freq="5min")}
    opens = minutes()["O"]
    assert np.allclose([opens[row.time, row.symbol] for row in fills.itertuples()], fills["execution_price"], rtol=1e-6)
    assert (fills.groupby([fills["time"].dt.date, "symbol"])["signed_quantity"].sum().abs() < 1e-9).all()


def test_without_a_flat_time_the_position_is_held_overnight():
    book = t.book(t.node("hold", t.leaf(clock_time), slot=t.times("every 1h 10:30-close")))
    weights = table(book, minutes())["BBB"]
    assert list(said(weights, DAYS[0])) == ["10:29", "11:29", "12:29", "13:29", "14:29", "15:29"]
    assert list(said(weights, HALF)) == ["10:29", "11:29", "12:29"]
    assert weights.notna().sum() == 6 * 4 + 3  # nothing else is said, no zero either


def test_a_half_day_drops_late_times_and_goes_flat_before_the_close():
    book = t.book(t.node("late", t.leaf(half), slot=t.times("10:30", "14:00", flat="15:40")))
    weights = table(book, minutes())["AAA"]
    assert list(said(weights, HALF)) == ["10:29"]
    assert weights[HALF].between_time("10:30", "12:53").isna().all()
    assert (weights[HALF].between_time("12:54", "12:59") == 0).all()  # the 12:54 bar ends at 12:55: fills there
    assert list(said(weights, DAYS[0])) == ["10:29", "13:59"]


def test_a_symbol_acts_on_its_first_own_bar_at_or_after_the_time():
    frame = without(minutes(), "AAA", "2026-11-25 10:34", "2026-11-25 10:36")
    frame = without(frame, "AAA", "2026-11-30 09:30", "2026-11-30 09:32")  # its first trade of the day comes late
    weights = table(t.book(t.node("clock", t.leaf(clock_time), slot=OPENING)), frame)
    late = said(weights["AAA"], "2026-11-25")
    assert "10:37" in late and late["10:37"] == pytest.approx(0.1037) and "10:39" in late
    assert "10:34" in said(weights["BBB"], "2026-11-25") and "10:37" not in said(weights["BBB"], "2026-11-25")
    assert list(said(weights["AAA"], "2026-11-30"))[:2] == ["09:33", "09:34"]
    assert list(said(weights["BBB"], "2026-11-30"))[:2] == ["09:30", "09:34"]


def test_a_minute_no_symbol_has_moves_the_decision_to_the_next_bar():
    frame = without(without(minutes(), "AAA", "2026-11-25 09:30"), "BBB", "2026-11-25 09:30")
    weights = table(t.book(t.node("clock", t.leaf(clock_time), slot=OPENING)), frame)
    assert list(said(weights["AAA"], "2026-11-25"))[:2] == ["09:31", "09:34"]


def test_a_symbol_without_bars_from_before_the_flat_time_is_sold_at_its_next_bar():
    frame = without(minutes(), "AAA", "2026-11-24 11:00", "2026-11-24 15:59")
    frame = without(frame, "AAA", "2026-11-25 09:30", "2026-11-25 09:30")
    slot = t.times("10:30", flat="11:20")
    _rows, fills = run(pt.weights("Core", t.book(t.node("late", t.leaf(half), slot=slot))), frame)
    first = fills[fills["symbol"] == "AAA"].sort_values("time").head(2)
    # sold at the first open after its first bar of the next day, not at 10:30
    assert [stamp.strftime("%m-%d %H:%M") for stamp in first["time"]] == ["11-24 10:30", "11-25 09:32"]


def test_a_late_time_never_carries_to_the_next_day():
    frame = without(minutes(), "AAA", "2026-11-24 15:20", "2026-11-24 15:58")
    weights = table(t.book(t.node("hold", t.leaf(half), slot=t.times("15:30"))), frame)["AAA"]
    assert said(weights, "2026-11-24") == {}  # its next bar ends at the close: nothing can fill today
    assert list(said(weights, "2026-11-25")) == ["15:29"]


def _gap(frame, start, end):
    """``frame`` without any symbol's bars from ``start`` to ``end``."""
    for symbol in ("AAA", "BBB"):
        frame = without(frame, symbol, start, end)
    return frame


def _traded(fills, day):
    return sorted({stamp.strftime("%H:%M") for stamp in fills["time"][fills["time"].dt.strftime("%Y-%m-%d") == day]})


def _held(fills, until):
    return fills[fills["time"] < pd.Timestamp(until, tz=ZONE)].groupby("symbol")["signed_quantity"].sum()


@pytest.mark.parametrize("end", ["11:20", "15:59"])
def test_an_entry_that_cannot_fill_before_the_flat_time_is_no_entry(end):
    """No symbol has a bar from 10:00 on: the next open comes at 11:21, or the next day."""
    book = t.book(t.node("late", t.leaf(half), slot=t.times("10:00", flat="11:20")))
    _rows, fills = run(pt.weights("Core", book), _gap(minutes(), "2026-11-25 10:00", f"2026-11-25 {end}"))
    assert _traded(fills, "2026-11-24") == _traded(fills, HALF) == ["10:00", "11:20"]
    assert _traded(fills, "2026-11-25") == []


def test_an_entry_that_cannot_fill_before_the_close_waits_for_the_next_decision():
    book = t.book(t.node("held", t.leaf(half), slot=t.times("15:30")))
    _rows, fills = run(pt.weights("Core", book), _gap(minutes(), "2026-11-24 15:30", "2026-11-24 15:59"))
    assert _traded(fills, "2026-11-24") == [] and _traded(fills, "2026-11-25") == ["15:30"]


def test_an_exit_that_cannot_fill_before_the_close_waits_for_the_next_decision():
    def out_from_the_25th(bars):
        out = bars.C * 0 + 0.4
        out[bars.C.index >= pd.Timestamp("2026-11-25", tz=ZONE)] = 0.0
        return out

    book = t.book(t.node("held", t.leaf(out_from_the_25th), slot=t.times("10:30", "15:30")))
    _rows, fills = run(pt.weights("Core", book), _gap(minutes(), "2026-11-25 10:30", "2026-11-25 15:59"))
    assert _traded(fills, "2026-11-25") == [] and _traded(fills, HALF) == ["10:30"]
    assert (_held(fills, f"{HALF} 10:31") == 0).all()


def test_a_part_that_decides_once_a_day_sells_at_its_next_decision():
    """The exit of the 25th expires in a hole to the close; the decision of the 27th says flat again and sells."""
    def out_from_the_25th(bars):
        return (bars.C * 0 + 0.4).mul(np.asarray(bars.C.index < pd.Timestamp("2026-11-25", tz=ZONE)), axis=0)

    frame = _gap(minutes(), "2026-11-25 10:30", "2026-11-25 15:59")
    book = t.book(t.node("held", t.leaf(out_from_the_25th), slot=t.times("10:30")))
    _rows, fills = run(pt.weights("Core", book), frame)
    assert _traded(fills, "2026-11-24") == ["10:30"] and _traded(fills, "2026-11-25") == []
    assert _traded(fills, HALF) == ["10:30"] and (_held(fills, f"{HALF} 10:31") == 0).all()
    # the data may end on the deciding bar: what comes after it is not known, and the exit is said
    last = frame[frame.index.get_level_values(0) <= pd.Timestamp("2026-11-25 10:29", tz=ZONE)]
    last.attrs.update(frame.attrs)
    assert (table(book, last).iloc[-1] == 0).all() and table(book, frame).loc[last.index[-1][0]].isna().all()


def test_a_part_that_could_not_enter_is_not_in_the_books_sum():
    """At 10:30 the next day the band decides alone: the late part's entry of the day before never filled."""
    frame = _gap(minutes(), "2026-11-24 15:30", "2026-11-24 15:59")
    book = t.book(t.node("late", t.leaf(half, size=0.4), slot=t.times("15:30")),
                  t.node("band", t.leaf(half, size=0.2), slot=t.times("10:30")))
    weights = table(book, frame)["AAA"]
    assert said(weights, "2026-11-24") == pytest.approx({"10:29": 0.2})
    assert said(weights, "2026-11-25") == pytest.approx({"10:29": 0.2, "15:29": 0.6})


def test_a_missed_exit_that_meets_the_next_entry_trades_to_the_new_target():
    frame = without(minutes(), "AAA", "2026-11-24 11:15", "2026-11-24 15:59")
    slot = t.times("09:31", flat="11:20")
    _rows, fills = run(pt.weights("Core", t.book(t.node("a", t.leaf(half, size=0.4), slot=slot))), frame)
    mine = fills[fills["symbol"] == "AAA"]
    assert _held(mine, "2026-11-25 09:31")["AAA"] == _held(mine, "2026-11-24 09:32")["AAA"] > 0  # not sold
    price = frame.loc[(pd.Timestamp("2026-11-25 09:30", tz=ZONE), "AAA"), "C"]
    assert _held(mine, "2026-11-25 09:32")["AAA"] * price == pytest.approx(0.4 * 1e6, rel=0.02)
    assert _held(mine, "2026-11-25 11:21")["AAA"] == 0


def test_a_missed_exit_stays_an_exit_when_the_next_entry_is_too_late():
    """AAA misses the flat time and trades again for one bar only the next day, as the last bar before a gap."""
    frame = without(minutes(), "AAA", "2026-11-24 11:15", "2026-11-24 15:59")
    frame = _gap(frame, "2026-11-25 09:31", "2026-11-25 11:30")
    book = t.book(t.node("a", t.leaf(half, size=0.4), slot=t.times("09:31", flat="11:20")))
    weights = table(book, frame)
    assert weights["AAA"]["2026-11-25"].iloc[0] == 0
    _rows, fills = run(pt.weights("Core", book), frame)
    assert _held(fills, "2026-11-25 11:32")["AAA"] == 0


def test_the_book_adds_what_each_part_holds_at_every_decision():
    book = t.book(t.node("early", t.leaf(half, size=0.2), slot=t.times("10:00", flat="11:00"), weight=0.5),
                  t.node("band", t.leaf(half, size=0.4), slot=t.times("10:30", "12:00")))
    weights, early = table(book, minutes())["AAA"], table(book, minutes(), "early")["AAA"]
    first, second = said(weights, DAYS[0]), said(weights, DAYS[1])
    assert first == pytest.approx({"09:59": 0.1, "10:29": 0.5, "10:59": 0.4, "11:59": 0.4})
    assert second == pytest.approx({"09:59": 0.5, "10:29": 0.5, "10:59": 0.4, "11:59": 0.4})
    assert (weights == 0).sum() == 0  # the band is held overnight, so no row says zero for the book
    assert said(early, DAYS[1]) == pytest.approx({"09:59": 0.2})  # a node standing alone, before its weight
    assert (early[DAYS[1]].between_time("10:59", "15:59") == 0).all()


def test_nested_nodes_blocks_and_trackers():
    slot = t.times("10:00", flat="11:00")
    book = t.book(t.node("both", t.node("a", t.leaf(half, size=0.9)), t.node("b", t.leaf(half, size=0.5)), slot=slot,
                         combine=t.priority(1.0), overlays=[t.scale(0.5), t.gross_cap(0.4)]),
                  event_overlays=[t.symbol_caps(long=0.15)])
    # a takes the budget of 1.0 (gross 1.8, scaled to 0.5 a symbol); times 0.5; capped to a gross of 0.4: 0.2; then 0.15
    assert said(table(book, minutes(), "a")["AAA"], DAYS[0]) == pytest.approx({"09:59": 0.9})
    assert said(table(book, minutes(), "both")["AAA"], DAYS[0]) == pytest.approx({"09:59": 0.2})
    assert said(table(book, minutes())["AAA"], DAYS[0]) == pytest.approx({"09:59": 0.15})
    sleeve = pt.weights("Core", book, trackers=True)
    assert len(sleeve.columns) == len(sleeve.strategies) == 4
    rows, _fills = run(sleeve, minutes())
    assert {"Core", "Core_a", "Core_b", "Core_both"} <= {row.get("strategy_name") for row in rows}


def test_a_symbol_without_a_bar_keeps_its_last_weight_in_the_others_caps():
    frame = without(minutes(), "AAA", "2026-11-24 09:59")

    def on_a_bar(bars):  # missing without the symbol's own bar
        return (bars.C > 0) * 0.5

    book = t.book(t.node("capped", t.leaf(on_a_bar), slot=t.times("10:00"), overlays=[t.gross_cap(0.6)]))
    assert said(table(book, frame)["BBB"], DAYS[0]) == pytest.approx({"09:59": 0.3})


def test_end_labelled_bars_and_five_minute_bars_give_the_same_decisions():
    frame = minutes()
    book = opening_book()
    start = table(book, frame)
    shifted = frame.copy()
    shifted.index = shifted.index.set_levels(shifted.index.levels[0] + pd.Timedelta("1min"), level=0)
    shifted.attrs.update(frame.attrs)
    end = table(book, shifted, bar_label="end")
    pd.testing.assert_frame_equal(start, end.set_axis(end.index - pd.Timedelta("1min")), check_freq=False)
    fives = t.book(t.node("trend", t.leaf(up), slot=t.times("every 5m 09:35-11:15", flat="11:20")))
    weights = table(fives, minutes(size=5), timeframe="5m")["AAA"]
    assert list(weights[DAYS[0]].between_time("09:30", "11:10").dropna().index.strftime("%H:%M")) == [
        at.strftime("%H:%M") for at in pd.date_range("2026-01-01 09:30", "2026-01-01 11:10", freq="5min")]


def test_a_lunch_break_and_a_session_over_midnight():
    halves = [pd.date_range(f"2026-11-24 {at}", periods=n, freq="5min", tz="Asia/Hong_Kong")
              for at, n in (("09:30", 30), ("13:00", 36))]
    night = pd.date_range("2026-11-23 17:00", "2026-11-24 15:55", freq="5min", tz="America/Chicago")
    for index, calendar, slot, expected in (
            (halves[0].append(halves[1]), "XHKG", t.times("every 1h 10:30-close", flat="15:50"),
             ["10:25", "11:25", "13:00", "13:25", "14:25", "15:25"]),  # 12:30 falls in the break: the next bar acts
            (night, "CME_Equity", t.times("18:00", "every 4h 20:00-08:00", flat="15:00"),
             ["17:55", "19:55", "23:55", "03:55", "07:55"])):
        frame = pd.DataFrame({name: 50.0 for name in "OHLC"} | {"V": 1.0}, index=pd.MultiIndex.from_product(
            [index, ["AAA"]], names=["date", "symbol"]))
        frame.attrs["timeframe"] = "5m"
        weights = table(t.book(t.node("a", t.leaf(half), slot=slot)), frame, timeframe="5m", calendar=calendar,
                        timezone=str(index.tz))["AAA"]
        assert list(weights[weights > 0].index.strftime("%H:%M")) == expected
        assert weights.iloc[-1] == 0


def test_blocks_that_read_one_row_work_on_decisions():
    slot = t.times("10:00", flat="11:00")
    book = t.book(t.node("a", t.leaf(half), slot=slot, overlays=[t.weekday_scale({"Tue": 0.5})]),
                  event_overlays=[t.pair_netting([["AAA", "BBB"]])])
    assert said(table(book, minutes(), "a")["AAA"], DAYS[0]) == pytest.approx({"09:59": 0.25})
    assert said(table(book, minutes(), "a")["AAA"], DAYS[1]) == pytest.approx({"09:59": 0.5})
    assert (table(book, minutes()).dropna() == 0).all(axis=None)  # one for one, nothing is left


def test_a_warm_up_counts_the_runs_bars():
    def three_days(bars):
        return (bars.C > bars.tf("1d", lambda d: d.C.rolling(3).mean())) * 0.5

    days = [str(day.date()) for day in pd.bdate_range("2026-10-05", periods=14)]
    book = t.book(t.node("a", t.leaf(three_days, warmup=4 * 390), slot=OPENING))
    weights = table(book, minutes(days), causal_check="on")["AAA"]
    assert weights[days[3]].isna().all() and weights[days[4]].notna().any()


def test_parallel_leaves_give_the_serial_table():
    serial = table(opening_book(), minutes())
    pd.testing.assert_frame_equal(serial, table(opening_book(), minutes(), fold_workers=2))


# --- coarser finished bars -------------------------------------------------------------------------------------------


def _read(fn, frame, **options):
    """The column ``fn`` (one output) on ``frame``."""
    from photontest.engine.rust.spec import _feature_provider_outputs

    marked = pt.column(fn)
    marked.__module__ = SELF
    globals()["_marked"] = marked
    spec = Column(f"{SELF}:_marked", alias="X")
    made = _feature_provider_outputs(frame, [], {**CLOCK, **options, "feature_providers": [spec]})
    return pd.DataFrame(made["outputs"]["X"], index=made["dates"], columns=made["symbols"])


@pytest.mark.parametrize("field, how", [("O", "first"), ("H", "max"), ("L", "min"), ("C", "last"), ("V", "sum")])
@pytest.mark.parametrize("size, code", [("5min", "5m"), ("60min", "1h")])
def test_coarse_bars_count_from_the_open_and_show_when_finished(field, how, size, code):
    frame = minutes()
    got = _read(lambda bars: bars.tf(code, lambda b: getattr(b, field)), frame)["AAA"]
    own = frame[field].unstack()["AAA"]
    opened = own.index.normalize() + pd.Timedelta("9h30min")
    ends = opened + ((own.index - opened) // pd.Timedelta(size) + 1) * pd.Timedelta(size)
    closes = opened + pd.to_timedelta(np.where(own.index.strftime("%Y-%m-%d") == HALF, 210, 390), unit="min")
    ends = ends.where(ends <= closes, closes)  # the last hour is short: it ends at the close
    coarse = own.groupby(ends).agg(how)
    expected = coarse.reindex(own.index + pd.Timedelta("1min"), method="ffill").set_axis(own.index)
    np.testing.assert_allclose(got, expected, rtol=1e-6)  # the run keeps prices in single precision
    assert got.iloc[:4].isna().all()  # nothing is finished yet


def test_finished_days_show_from_the_next_session_on():
    frame = minutes()
    got = _read(lambda bars: bars.tf("1d", lambda d: d.C), frame)["AAA"]
    closes = frame["C"].unstack()["AAA"].groupby(lambda stamp: stamp.strftime("%Y-%m-%d")).last()
    assert got[DAYS[0]].iloc[:-1].isna().all()
    for before, day in zip(DAYS, DAYS[1:]):
        assert np.allclose(got[day].iloc[:-1], closes[before]) and np.isclose(got[day].iloc[-1], closes[day])


def test_a_bar_whose_start_the_data_lacks_is_missing():
    frame = minutes()
    cut = frame[frame.index.get_level_values(0) >= pd.Timestamp("2026-11-24 09:32", tz=ZONE)]
    got = _read(lambda bars: bars.tf("5m", lambda b: b.O), cut)["AAA"]
    assert got["2026-11-24"].between_time("09:30", "09:38").isna().all() and got["2026-11-24"].iloc[7] > 0
    assert _read(lambda bars: bars.tf("1d", lambda d: d.O), cut)["AAA"]["2026-11-25"].iloc[:-1].isna().all()


def _daily(days, closes, symbols=("AAA", "BBB")):
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(days), symbols], names=["date", "symbol"])
    values = np.repeat(np.asarray(closes, dtype=float), len(symbols))
    out = pd.DataFrame({name: values for name in ("O", "H", "L", "C")} | {"V": 1e6}, index=index)
    out.attrs["timeframe"] = "1d"
    return out


def test_a_supplied_daily_input_is_what_the_days_read():
    days = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-30", "2026-12-01"]
    daily = _daily(days, [10, 20, 30, 40, 50, 70, 80])  # 11-27 is missing
    last = _read(lambda bars: bars.tf("1d", lambda d: d.C), minutes(), tf_data={"1d": daily})["AAA"]
    mean = _read(lambda bars: bars.tf("1d", lambda d: d.C.rolling(3).mean()), minutes(), tf_data={"1d": daily})["AAA"]
    assert (last["2026-11-24"].iloc[:-1] == 30).all() and (last["2026-11-27"].iloc[:-1] == 50).all()
    assert (mean["2026-11-24"].iloc[:-1] == 20).all()  # days before the first minute bar count
    assert last["2026-11-30"].iloc[:-1].isna().all()  # a missing day is missing, never an older one
    assert (last["2026-12-01"].iloc[:-1] == 70).all()


def test_a_rule_on_coarse_bars_reads_days_too():
    def below_yesterday(b):
        return (b.C < b.tf("1d", lambda d: d.C)) * 1.0

    frame = minutes()
    got = _read(lambda bars: bars.tf("5m", below_yesterday), frame)["AAA"]
    five, days = (_read(lambda bars: bars.tf(size, lambda b: b.C), frame)["AAA"] for size in ("5m", "1d"))
    for day in DAYS[1:]:
        rows = got[day].iloc[4:-1]  # the close's own 5-minute bar already has today as a finished day
        assert (rows == (five < days)[day].iloc[4:-1]).all()
    assert 0 < got.mean() < 1


def test_a_coarse_rule_that_reads_days_is_missing_before_the_first_coarse_bar():
    frame = minutes()
    at = frame.index.get_level_values(0)
    early = frame[at < pd.Timestamp("2026-11-24 10:00", tz=ZONE)]
    early.attrs.update(frame.attrs)
    rule = lambda bars: bars.tf("1h", lambda h: h.C - h.tf("1d", lambda d: d.C))  # noqa: E731
    assert _read(rule, early).isna().all(axis=None)
    assert _read(rule, frame)["AAA"][DAYS[1]].notna().any()


def test_an_existing_leaf_runs_on_coarser_bars_with_its_parameters():
    direct = _read(lambda bars: bars.tf("1h", up, size=0.1), minutes())
    assert set(np.unique(direct.dropna())) == {-0.1, 0.1}


# --- look-ahead ------------------------------------------------------------------------------------------------------


def next_bar(bars):
    return bars.tf("5m", lambda b: (b.C.shift(-1) > b.C) * 0.4)


def not_next_bar(bars):
    return bars.tf("5m", lambda b: ~(b.C.shift(-1) > b.C) * 0.4)


def next_minute(bars):
    return (bars.C.shift(-1) > bars.C) * 0.4


def unfinished_bar(bars):
    """Its own 5-minute bars, each shown from its first minute on: right at 09:35, a leak at 09:31."""
    close = bars.C.groupby(bars.C.index.floor("5min")).transform("last")
    return (close > bars.O) * 0.4


def rank_of_the_next(bars):
    return (bars.C.shift(-5) / bars.C).rank(axis=1).fillna(0.0) * 0.1


def todays_close(bars):
    return bars.tf("1d", lambda d: ~(d.C.shift(-1) > d.C) * 0.4)


LONG = [str(day.date()) for day in pd.bdate_range("2026-11-16", "2026-12-04") if str(day.date()) != "2026-11-26"]
SAMPLES = [(days, seed) for seed in range(3) for days in (DAYS, DAYS[:4], (*DAYS, "2026-12-02"))]


@pytest.mark.parametrize("leaf", [next_bar, not_next_bar, next_minute, unfinished_bar, rank_of_the_next, todays_close])
def test_a_leaf_that_reads_a_later_bar_is_caught_on_every_sample(leaf):
    book = t.book(t.node("leak", t.leaf(leaf), slot=OPENING))
    for days, seed in SAMPLES:
        with pytest.raises(CausalCheckError, match="node 'leak'"):
            table(book, minutes(days, seed=seed), causal_check="on")


def _only_at(bars, clock, value):
    """``value`` on the rows of the bar labelled ``clock``, an honest 0.1 elsewhere."""
    out = bars.C * 0 + 0.1
    at = bars.C.index.strftime("%H:%M") == clock
    out[at] = value[at]
    return out


def two_future_closes(bars):
    """At 09:31 it buys when the next two closes rise; at 10:30 it is honest."""
    return _only_at(bars, "09:30", (bars.C.shift(-2) > bars.C.shift(-1)) * 0.4)


def next_bar_is_up(bars):
    return _only_at(bars, "09:30", (bars.C.shift(-1) > bars.O.shift(-1)) * 0.4)


@pytest.mark.parametrize("rising", [True, False])
@pytest.mark.parametrize("leaf", [two_future_closes, next_bar_is_up])
@pytest.mark.parametrize("test", ["cut", "future_change"])
def test_a_leaf_that_compares_later_prices_is_caught(leaf, rising, test, monkeypatch):
    """Also where the leak gives a target of zero, and by each of the two tests alone where it can show."""
    if test == "cut" and not rising:
        pytest.skip("cut history gives no rise either: the same zero")
    monkeypatch.setattr(causal_check, "TESTS", (test,))
    days = ("2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20")
    frame = minutes(days)
    step = frame.groupby(["symbol", frame.index.get_level_values(0).date]).cumcount()
    close = 100.0 + (step if rising else -step) * 0.01
    frame = frame.assign(O=close - (0.005 if rising else -0.005), C=close, H=close + 0.02, L=close - 0.02)
    frame.attrs["timeframe"] = "1m"
    book = t.book(t.node("leak", t.leaf(leaf), slot=t.times("09:31", "10:30")))
    with pytest.raises(CausalCheckError, match="node 'leak'"):
        table(book, frame, causal_check="on")


def test_a_decision_before_the_lunch_break_is_checked():
    """The bar after the break is the next one the calendar has: a noon rule that reads it is caught, both ways."""
    days = pd.bdate_range("2026-11-16", periods=6)
    index = pd.DatetimeIndex(np.concatenate([pd.date_range(f"{day.date()} {at}", periods=n, freq="5min")
                                             for day in days for at, n in (("09:30", 30), ("13:00", 36))]),
                             ).tz_localize("Asia/Hong_Kong")
    close = 50.0 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.002, (len(index), 2)), axis=0))
    frame = pd.DataFrame(close, index=index, columns=["AAA", "BBB"]).rename_axis(index="date", columns="symbol").stack()
    frame = pd.DataFrame({name: frame for name in "OHLC"} | {"V": 1.0})
    frame.attrs["timeframe"] = "5m"
    options = {"timeframe": "5m", "calendar": "XHKG", "timezone": "Asia/Hong_Kong", "causal_check": "on"}
    for leaf in (next_minute, lambda bars: ~(bars.C.shift(-1) > bars.C) * 0.4):
        with pytest.raises(CausalCheckError, match="node 'noon'"):
            table(t.book(t.node("noon", t.leaf(leaf), slot=t.times("12:00"))), frame, **options)
    # a flat time inside the break: the noon decision never fills before it, with or without later bars
    slots = (t.node("never", t.leaf(half), slot=t.times("12:00", flat="12:30")),
             t.node("noon", t.leaf(half, size=0.2), slot=t.times("12:00", flat="15:00")))
    weights = table(t.book(*slots), frame, **options)["AAA"]
    assert set(weights[weights > 0]) == {0.2}


def test_a_check_beside_a_gap_in_every_symbols_bars_passes():
    """A decision before a gap may be too late to fill, which cut history cannot know: the check does not cut there."""
    frame = minutes(LONG)
    for day in LONG[2:]:
        frame = _gap(frame, f"{day} 10:00", f"{day} 11:25")
    book = t.book(t.node("early", t.leaf(half, size=0.2), slot=t.times("10:00", flat="11:20")),
                  t.node("later", t.leaf(half, size=0.2), slot=t.times("10:00", "12:00", flat="15:00")))
    weights = table(book, frame, causal_check="on")["AAA"]
    assert said(weights, LONG[4]) == pytest.approx({"09:59": 0.2, "11:26": 0.2, "11:59": 0.2})


@pytest.mark.parametrize("book", [
    t.book(t.node("days", t.leaf(gap), slot=OPENING)),
    t.book(t.node("days", t.leaf(band, lookback=20, warmup=390), slot=t.times("every 1h 10:30-close")))])
def test_a_warm_up_that_is_too_short_is_caught(book):
    with pytest.raises(CausalCheckError, match="short-history test.*raise warmup"):
        table(book, minutes(LONG), causal_check="on")


def test_a_leak_through_the_supplied_days_is_caught():
    frame = minutes(LONG)
    closes = frame["C"].unstack()["AAA"].groupby(lambda stamp: stamp.strftime("%Y-%m-%d")).last()
    daily = _daily(["2026-11-13", *closes.index], [99.0, *closes])
    leak = t.book(t.node("leak", t.leaf(todays_close), slot=OPENING))
    with pytest.raises(CausalCheckError, match="node 'leak'"):
        table(leak, frame, causal_check="on", tf_data={"1d": daily})
    table(opening_book(), frame, causal_check="on", tf_data={"1d": daily})
    # a pass is remembered for these days only
    late = t.book(t.node("days", t.leaf(gap), slot=OPENING))
    table(late, frame, causal_check="on", tf_data={"1d": daily})
    with pytest.raises(CausalCheckError, match="short-history"):
        table(late, frame, causal_check="on")


@pytest.mark.parametrize("workers", (1, 2))
def test_a_remembered_pass_names_the_days_a_worker_read(workers):
    """The same bars with other supplied days are another question, also when only a forked worker read the days."""
    def reads_tomorrow_above_150(bars):
        days = bars.tf("1d", lambda d: d.C)
        return (days.shift(-390) > days).where(days > 150, False) * 0.4

    frame = minutes(LONG)
    dates = ["2026-11-13", *dict.fromkeys(LONG)]
    book = t.book(t.node("two", t.leaf(half, size=0.1), t.leaf(reads_tomorrow_above_150), slot=OPENING))
    low, high = (_daily(dates, start + np.arange(len(dates))) for start in (100.0, 200.0))
    table(book, frame, causal_check="on", tf_data={"1d": low}, fold_workers=workers)
    with pytest.raises(CausalCheckError, match="node 'two'"):
        table(book, frame, causal_check="on", tf_data={"1d": high}, fold_workers=workers)


def test_honest_books_pass_the_check():
    for days, seed in ((LONG, 0), (LONG[:-1], 1), (LONG[:-3], 2)):
        frame = without(minutes(days, seed=seed), "AAA", "2026-11-25 10:34", "2026-11-25 10:36")
        table(opening_book(), frame, causal_check="on")
        table(t.book(t.node("band", t.leaf(band, warmup=390), slot=t.times("every 1h 10:30-close"))), frame,
              causal_check="on")


# --- refusals --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("slot", ["day", "overnight"])
def test_daily_slots_on_minute_bars_point_to_times(slot):
    book = t.book(t.node("gap", t.leaf(half), slot=slot))
    with pytest.raises(FeatureProviderError, match=rf"node 'gap'.*{slot}.*t\.times"):
        table(book, minutes())


def test_close_to_close_on_minute_bars_still_trades_every_bar():
    weights = table(t.book(t.node("every", t.leaf(half), slot="close_to_close")), minutes(), part="book")
    assert weights.isna().all(axis=None)  # held through the open: only the close target says it


@pytest.mark.parametrize("at, flat, text", [
    ((), None, "at least one time"), (("9h31",), None, "9h31"), (("every 5m",), None, "every 5m"),
    (("every 7m 09:35-10:00",), None, "7m"), (("every 1d 09:35-10:00",), None, "1d"),
    (("09:31",), "25:00", "25:00"), (("24:10",), None, "24:10")])
def test_a_time_that_does_not_read_is_refused_when_written(at, flat, text):
    with pytest.raises(ValueError, match=text):
        t.times(*at, flat=flat)


@pytest.mark.parametrize("slot, options, text", [
    (t.times("09:31"), {"timeframe": "5m"}, "09:31.*5m"),
    (t.times("09:30"), {}, "09:30.*open"),
    (t.times("17:00"), {}, "17:00"),
    (t.times("every 5m 11:00-10:00"), {}, "ends before"),
    (t.times("12:00", flat="11:00"), {}, "12:00.*flat"),
    (t.times("09:31"), {"calendar": None}, "calendar"),
    (t.times("09:31"), {"bar_label": None}, "bar_label"),
    (t.times("09:31"), {"timeframe": "1d"}, "finer than a day")])
def test_times_that_cannot_work_on_these_bars_are_refused(slot, options, text):
    frame = minutes(size=5) if options.get("timeframe") == "5m" else minutes()
    with pytest.raises(FeatureProviderError, match=text):
        table(t.book(t.node("a", t.leaf(half), slot=slot)), frame, **options)


def test_one_book_has_daily_slots_or_times():
    with pytest.raises(ValueError, match="daily slot"):
        t.book(t.node("a", t.leaf(half), slot="day"), t.node("b", t.leaf(half), slot=OPENING))


@pytest.mark.parametrize("node, book, name", [
    ({"overlays": [t.vol_target(0.1, 20)]}, {}, "vol_target"),
    ({"overlays": [t.rebalance("week_end")]}, {}, "rebalance"),
    ({"overlays": [t.drawdown_brake(0.1, 0.5)]}, {}, "drawdown_brake"),
    ({"overlays": [t.overlay(lambda weights, returns, bars: weights, name="mine")]}, {}, "mine"),
    ({"combine": t.inverse_vol(20)}, {}, "inverse_vol"),
    ({}, {"event_overlays": [t.hedge("AAA", lookback=20)]}, "hedge"),
    ({}, {"event_overlays": [t.interval_cap(1.0, 1.0)]}, "interval_cap")])
def test_blocks_that_count_days_or_need_prices_are_refused_by_name(node, book, name):
    with pytest.raises(ValueError, match=f"{name}.*decision times"):
        t.book(t.node("a", t.leaf(half), slot=OPENING, **node), **book)


def test_coarse_sizes_are_checked():
    for size, text in (("7m", "7m"), ("1w", "1w")):
        with pytest.raises(FeatureProviderError, match=text):
            _read(lambda bars: bars.tf(size, lambda b: b.C), minutes())
    with pytest.raises(FeatureProviderError, match="1m.*5m"):
        _read(lambda bars: bars.tf("1m", lambda b: b.C), minutes(size=5), timeframe="5m")
    with pytest.raises(FeatureProviderError, match="calendar"):
        _read(lambda bars: bars.tf("5m", lambda b: b.C), minutes(), calendar=None)


def test_live_refuses_a_book_with_decision_times():
    sleeve = pt.weights("Core", opening_book())
    with pytest.raises(FeatureProviderError, match="Core_book_open.*not live-safe"):
        load_feature_providers(normalize_feature_provider_specs({"feature_providers": sleeve.columns}),
                               engine_mode="live")


def test_latest_weights_is_for_daily_slots():
    with pytest.raises(ValueError, match="decision times"):
        pt.latest_weights(pt.weights("Core", opening_book()), minutes(), CLOCK)
