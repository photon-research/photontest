"""W1b feature 2: real daily bars supplied beside minute bars (``tf_data: {"1d": frame}``) feed ``Daily()``.

- ``Daily(x)`` at lag 1 or more reads the supplied rows (completed days), its own history before the first minute
  bar included; ``Daily(x, 0)`` (the forming day) stays built from the minutes, where a column only the daily bars
  have is missing.
- The Rust core runs the plain form (one Daily frame holding exactly the run's symbols, no strategy, Session or Data
  clock) and gives the Python engine's result.
- A session after the source's last row reads missing (a stale source shows). Live adds an empty row for every
  session after its file's last date, so lag 1 reads yesterday's row and the forming day is built from the minutes,
  as in a full-file backtest. A full-file backtest and a supplied weekly source are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.engine.mtf import resolve_mtf
from photontest.shared_cache import SharedDataCache

SYMBOLS = ("AAA", "BBB")
DAYS = pd.bdate_range("2024-03-04", periods=8)


def _minutes(days=DAYS, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in SYMBOLS:
        price, rows = 100.0, []
        for day in days:
            index = pd.date_range(f"{day.date()} 09:30", periods=390, freq="1min")
            close = price * np.exp(np.cumsum(rng.normal(0.0, 0.0008, 390)))
            open_ = np.r_[price, close[:-1]]
            price = close[-1]
            rows.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.0002,
                                      "L": np.minimum(open_, close) * 0.9998, "C": close, "V": 1000.0}, index=index))
        frame = pd.concat(rows)
        frame.index = pd.MultiIndex.from_arrays([frame.index, [symbol] * len(frame)], names=["date", "symbol"])
        parts.append(frame)
    return pd.concat(parts).sort_index()


def _daily(minutes: pd.DataFrame, *, history: int = 0, seed: int = 11) -> pd.DataFrame:
    """The official daily bars: the minutes' days with a wider high on every other day (an auction print the minute
    bars miss), after ``history`` earlier days of their own."""
    stamps = minutes.index.get_level_values(0).normalize()
    grouped = minutes.groupby([stamps, minutes.index.get_level_values(1)])
    daily = pd.DataFrame({"O": grouped.O.first(), "H": grouped.H.max(), "L": grouped.L.min(), "C": grouped.C.last(),
                          "V": grouped.V.sum()})
    daily.index.names = ["date", "symbol"]
    daily["H"] += np.arange(len(daily)) % 2 * 3.0
    if history:
        rng = np.random.default_rng(seed)
        first = daily.index.get_level_values(0).min()
        dates = pd.bdate_range(end=first - pd.offsets.BDay(1), periods=history)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (history, len(SYMBOLS))), axis=0))
        spread = rng.uniform(0.5, 4.0, (history, len(SYMBOLS)))
        earlier = pd.DataFrame({"O": close.ravel(), "H": (close + spread).ravel(), "L": (close - spread / 2).ravel(),
                                "C": close.ravel(), "V": 1e6},
                               index=pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"]))
        daily = pd.concat([earlier, daily]).sort_index()
    daily.attrs.update(timeframe="1d")
    return daily


def _read(expression: str, minutes: pd.DataFrame, tf_data) -> pd.DataFrame:
    """The prepared column of one timeframe read, one row per session (its first minute: the value all day)."""
    cache = SharedDataCache.from_df(minutes, dtype="float64")
    strategy = pt.AdvancedStrategy(name="R", side="long", entry_setup=f"{expression} > 0", exit_rule="False")
    _, _, injected, _ = resolve_mtf([strategy], {}, cache, base_tf="1m", tf_data=tf_data)
    (values,) = injected.values()
    frame = pd.DataFrame(values, index=pd.DatetimeIndex(cache.all_dates), columns=cache.symbols)
    return frame.groupby(frame.index.normalize()).first()


def _range(daily: pd.DataFrame) -> pd.DataFrame:
    return (daily.H - daily.L).unstack()


def _before(daily: pd.DataFrame, day) -> pd.DataFrame:
    out = daily.loc[daily.index.get_level_values(0) < day].copy()
    out.attrs.update(daily.attrs)
    return out


# --- the reads -----------------------------------------------------------------------------------------------------


def test_supplied_daily_bars_give_the_daily_reads_where_the_minute_built_bars_differ():
    minutes = _minutes()
    daily = _daily(minutes)
    supplied = _read("Daily(H - L)", minutes, {"1d": daily})
    built = _read("Daily(H - L)", minutes, None)
    hand = _range(daily).shift(1)  # lag 1: the previous session's official range
    np.testing.assert_allclose(supplied.iloc[1:].to_numpy(), hand.iloc[1:].to_numpy(), rtol=1e-5)
    assert (np.abs(supplied.iloc[1:] - built.iloc[1:]).to_numpy() > 2.9).any()  # the auction highs show


def _padded(daily: pd.DataFrame, day) -> pd.DataFrame:
    """The live shape: the rows before ``day`` and an empty row for every session from ``day`` on."""
    out = _before(daily, day).reindex(daily.index)
    out.attrs.update(daily.attrs)
    return out


def test_a_session_after_the_daily_source_reads_missing_unless_it_has_its_empty_row():
    minutes = _minutes()
    daily = _daily(minutes)
    full = _read("Daily(H - L)", minutes, {"1d": daily})
    # a full file: every session has its row, nothing changes
    np.testing.assert_allclose(full.iloc[1:].to_numpy(), _range(daily).shift(1).iloc[1:].to_numpy(), rtol=1e-5)
    # a source ending yesterday: the last session reads nothing (a stale source shows)
    assert _read("Daily(H - L)", minutes, {"1d": _before(daily, DAYS[-1])}).iloc[-1].isna().all()
    # live's shape, an empty row for today: the last session reads yesterday's row, the forming day the minutes
    live = _read("Daily(H - L)", minutes, {"1d": _padded(daily, DAYS[-1])})
    np.testing.assert_allclose(live.to_numpy()[1:], full.to_numpy()[1:], rtol=1e-5)
    forming = _read("Daily(C, 0)", minutes, {"1d": _padded(daily, DAYS[-1])})
    np.testing.assert_allclose(forming.to_numpy(), _read("Daily(C, 0)", minutes, {"1d": daily}).to_numpy(), rtol=1e-6)
    # two days late, empty rows for yesterday and today: the last session reads nothing
    stale = _read("Daily(H - L)", minutes, {"1d": _padded(daily, DAYS[-2])})
    assert stale.iloc[-1].isna().all()
    np.testing.assert_allclose(stale.iloc[-2].to_numpy(), full.iloc[-2].to_numpy(), rtol=1e-5)
    # a live file that already holds today's partial row: lag 1 is still yesterday (today's row is its own period)
    partial = daily.copy()
    partial.loc[(DAYS[-1], slice(None)), "H"] += 50.0
    today = _read("Daily(H - L)", minutes, {"1d": partial})
    np.testing.assert_allclose(today.iloc[-1].to_numpy(), full.iloc[-1].to_numpy(), rtol=1e-5)


def test_a_supplied_weekly_source_keeps_the_old_rule():
    minutes = _minutes(pd.bdate_range("2024-03-04", periods=15))  # three weeks
    stamps = minutes.index.get_level_values(0)
    week = stamps.to_period("W-FRI").end_time.normalize()
    grouped = minutes.groupby([week, minutes.index.get_level_values(1)])
    weekly = pd.DataFrame({"O": grouped.O.first(), "H": grouped.H.max(), "L": grouped.L.min(),
                           "C": grouped.C.last(), "V": grouped.V.sum()})
    weekly.index.names = ["date", "symbol"]
    weekly = weekly.loc[weekly.index.get_level_values(0) < weekly.index.get_level_values(0).max()]  # ends a week early
    weekly.attrs.update(timeframe="1w")
    read = _read("Weekly(H - L)", minutes, {"1w": weekly})
    assert read.iloc[-5:].isna().all().all()  # the week after the source's last row stays missing


def test_a_column_only_the_daily_bars_have_is_read_at_lag_one_and_unknown_at_lag_zero():
    """A precomputed daily column (``Daily(AtrZ)``-style) reads the completed day; the forming day (lag 0) is built
    from the minutes, which do not have it, so it is missing there (static metadata stays known: existing rule)."""
    minutes = _minutes()
    daily = _daily(minutes).assign(Z=lambda frame: np.arange(len(frame), dtype=float))
    read = _read("Daily(Z)", minutes, {"1d": daily})
    np.testing.assert_allclose(read.iloc[1:].to_numpy(), daily.Z.unstack().shift(1).iloc[1:].to_numpy())
    assert _read("Daily(Z, 0)", minutes, {"1d": daily}).isna().all().all()


# --- the Rust core -------------------------------------------------------------------------------------------------


def _run(strategy, minutes, core, tf_data):
    options = {"core": core, "timeframe": "1m", **({"tf_data": tf_data} if tf_data else {})}
    result = pt.run_backtest_advanced_fast(strategy, minutes, initial_capital=100_000, options=options)
    return result if isinstance(result, dict) else result[0]


def _trades(result):
    return [(str(t["entry_date"]), t["symbol"], round(float(t["entry_price"]), 6), round(float(t["exit_price"]), 6))
            for t in result["trades"]]


def test_rust_equals_python_on_a_minute_book_reading_a_daily_atr_z_score():
    """The W2 shape: an entry filter on the z-score of the daily true range over 100 sessions, which the supplied
    daily history makes ready on the first minute session (minute-built days would need 100 sessions of minutes)."""
    minutes = _minutes()
    daily = _daily(minutes, history=120)
    strategy = pt.AdvancedStrategy(
        name="ZBreak", side="long", max_positions=2, qty_type="percent", quantity=0.4,
        entry_setup="BarTime == 1000 and Daily((ATR(1) - MA(ATR(1), 100)) / StdDev(ATR(1), 100)) > -0.5",
        exit_rule="bars_held >= 30")
    rust = _run(strategy, minutes, "rust_only", {"1d": daily})
    python = _run(strategy, minutes, "python", {"1d": daily})
    assert rust["core_path"] == "rust"
    assert _trades(rust) and _trades(rust) == _trades(python)
    assert rust["final_equity"] == pytest.approx(python["final_equity"], rel=1e-9)
    assert not _run(strategy, minutes, "rust_only", None)["trades"]  # minute-built days: not ready yet


def test_rust_equals_python_on_live_shape_daily_source():
    """Live's shape: the file ends yesterday and today has its empty row (lag 1 and the forming day both read)."""
    minutes = _minutes()
    daily = _padded(_daily(minutes), DAYS[-1])
    strategy = pt.AdvancedStrategy(name="Wide", side="long", max_positions=2, qty_type="percent", quantity=0.4,
                                   entry_setup="BarTime == 1000 and Daily(H - L) > 0 and Daily(C, 0) > 0",
                                   exit_rule="bars_held >= 30")
    rust = _run(strategy, minutes, "rust_only", {"1d": daily})
    python = _run(strategy, minutes, "python", {"1d": daily})
    assert rust["core_path"] == "rust" and _trades(rust) == _trades(python)
    assert any(int(entry) >= 390 * (len(DAYS) - 1) for entry, *_ in _trades(rust))  # the last session trades


def test_other_supplied_forms_keep_the_rust_refusal():
    minutes = _minutes()
    daily = _daily(minutes)
    strategy = pt.AdvancedStrategy(name="Wide", side="long", entry_setup="Daily(H - L) > 2.5", exit_rule="False")
    extra = pd.concat([daily, daily.xs("AAA", level=1, drop_level=False).rename(index={"AAA": "ZZZ"}, level=1)])
    extra.attrs.update(daily.attrs)
    for tf_data in ({"1d": extra}, {"1d": daily.drop(index="BBB", level=1)}):
        with pytest.raises(Exception, match="supplied timeframe bars"):
            _run(strategy, minutes, "rust_only", tf_data)


def test_the_daily_input_example_runs_on_the_rust_core():
    from examples.intraday_mtf import daily_input

    result = daily_input.run()
    assert result["core_path"] == "rust" and result["trades"]
