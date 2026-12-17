"""Daily(expr[, lag]) on an intraday base clock: the Rust core trades as the Python engine, trade by trade."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

# 5-minute sessions: a half session (07-03, two bars), no 07-04 (holiday), a DST change is not needed here
_SESSIONS = {"2024-07-01": 6, "2024-07-02": 6, "2024-07-03": 2, "2024-07-05": 6, "2024-07-08": 6,
             "2024-07-09": 6, "2024-07-10": 6, "2024-07-11": 6}
_OPTIONS = dict(timeframe="5m", bar_label="close", time_index_guard="off", liquidate_on_end=True)


def _frame(missing=False):
    dates = pd.DatetimeIndex([pd.Timestamp(f"{day} 09:35") + pd.Timedelta(minutes=5 * k)
                              for day, bars in _SESSIONS.items() for k in range(bars)], tz="America/New_York")
    rng = np.random.default_rng(7)
    parts = []
    for symbol in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(dates)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.004, len(dates)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.004, len(dates)))
        volume = rng.integers(100, 1000, len(dates)).astype(float)
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame(dict(O=open_, H=high, L=low, C=close, V=volume), index=index))
    frame = pd.concat(parts).sort_index()
    if missing:  # BBB misses a mid-session bar and the first bar of a session
        frame = frame.drop([(dates[8], "BBB"), (dates[20], "BBB")])
    return frame


def _trades(core, frame, options=None, **fields):
    strategy = AdvancedStrategy(name="DailyExpr", side="long", exit_rule="BarsHeld >= 2", qty_type="shares",
                                quantity=10, max_positions=2, **fields)
    result = run_backtest(strategy, frame, options={**_OPTIONS, **(options or {}), "core": core})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9), round(t["exit_price"], 9),
             t["shares"]) for t in result["trades"]]


def _same(frame=None, options=None, **fields):
    frame = _frame() if frame is None else frame
    python = _trades("python", frame, options, **fields)
    assert python, "the case must trade"
    assert _trades("rust_only", frame, options, **fields) == python
    return python


@pytest.mark.parametrize("form", ["Daily(MA(C, 3))", "Daily(H)", "Daily(L)", "Daily(O)", "Daily(C, 2)",
                                  "Daily(Highest(H, 2))", "Daily(mid)", "Daily(mid, 2)"])
@pytest.mark.parametrize("missing", [False, True])
def test_daily_price_forms_match_python(form, missing):
    setup = f"C > {form}" if "L" in form or "mid" in form or "MA" in form else f"C < {form}"
    _same(_frame(missing), {"library": {"mid": "(H + L) / 2"}}, entry_setup=setup)


@pytest.mark.parametrize("missing", [False, True])
def test_daily_volume_matches_python(missing):
    _same(_frame(missing), entry_setup="V * 6 > Daily(V)")


def test_library_item_reading_daily_matches_python():
    _same(options={"library": {"trend": "Daily(C) > Daily(MA(C, 3))"}}, entry_setup="trend & SessionBarNum = 2")


@pytest.mark.parametrize("form", ["Daily(C)", "Daily(MA(C, 2))", "Daily(H)"])
def test_first_session_has_no_completed_session(form):
    # Every lag-1 read is missing on the first session: nothing enters there, on either core.
    trades = _same(entry_setup=f"{form} > 0")
    first_session_rows = _SESSIONS["2024-07-01"]
    assert min(entry for _, entry, *_ in trades) >= first_session_rows


def test_half_session_is_one_completed_day():
    # 07-03 has two bars; 07-05's first bars read 07-03's high, not 07-02's.
    frame = _frame()
    trades = _same(frame, entry_setup="SessionBarNum = 1 & Daily(H) > 0 & Daily(H, 2) > 0")
    dates = frame.index.get_level_values("date").unique()
    days = {str(dates[entry].date()) for _, entry, *_ in trades}
    assert "2024-07-05" in days and "2024-07-01" not in days and "2024-07-02" not in days


@pytest.mark.parametrize("setup", ["SessionBarNum >= 2 & C > Daily(MA(C, 2))", "C > Daily(H) * 0.995",
                                   "C < Daily(L, 2) * 1.005"])
def test_a_later_bar_does_not_change_earlier_decisions(setup):
    # No look-ahead: a spike on 07-09's last bar leaves every entry decided before it unchanged.
    frame = _frame()
    dates = frame.index.get_level_values("date").unique()
    spike = int(np.flatnonzero(dates.normalize() == pd.Timestamp("2024-07-09", tz="America/New_York"))[-1])
    before = _same(frame, entry_setup=setup)
    frame.loc[(dates[spike], "AAA"), ["H", "C"]] = 1_000.0
    frame.loc[(dates[spike], "AAA"), "L"] = 1.0
    after = _same(frame, entry_setup=setup)
    assert [row[:2] for row in after if row[1] <= spike] == [row[:2] for row in before if row[1] <= spike]


@pytest.mark.parametrize("setup,library,options,match", [
    ("C > Weekly(C)", {}, {}, "(?i)weekly"),
    ("C > Hourly(C)", {}, {}, "(?i)hourly"),
    ("C > TF(d1, C)", {}, {}, "(?i)tf\\(d1|name:d1"),
    ("Extern(AAA, Daily(MA(C, 2))) > 0", {}, {}, "inside Extern"),
    ("Extern(AAA, trend) > 0", {"trend": "Daily(H)"}, {}, "inside Extern"),
    ("C > Daily(MA(C, 2))", {"c": "H"}, {}, "intraday base clock"),
    ("C > Daily(H, 0)", {}, {}, "whole-number lag"),
    ("Daily(C, 0) > Daily(C)", {}, {}, "whole-number lag"),
    ("C > fh", {"fh": "Daily(MA(C, 2), 0)"}, {}, "whole-number lag"),
    ("C > Daily(H, 0.5)", {}, {}, "whole-number lag"),
    ("C > Daily(H, n)", {"n": "1"}, {}, "whole-number lag"),
    ("C > Daily(Extern(AAA, C))", {}, {}, "Extern inside Daily"),
    ("C > Daily(ref) + 0", {"ref": "Extern(AAA, C)"}, {}, "Extern inside Daily"),
    ("C > reg", {"reg": "Daily\t(MA(C, 2))"}, {"rt_use_available_bars": False, "use_available_bars": False},
     "strict-window warm-up with Daily"),
    ("C > Daily(MA(C, 2))", {}, {"rt_use_available_bars": False, "use_available_bars": False},
     "strict-window warm-up with Daily"),
])
def test_remaining_daily_forms_refuse(setup, library, options, match):
    with pytest.raises(RustFallbackRefused, match=match):
        _trades("rust_only", _frame(), {"library": library, **options}, entry_setup=setup)


def test_daily_on_a_daily_base_clock_refuses():
    frame = _frame()
    daily = frame.groupby([frame.index.get_level_values("date").normalize().tz_localize(None),
                           frame.index.get_level_values("symbol")]).agg(
        dict(O="first", H="max", L="min", C="last", V="sum"))
    daily.index.names = ["date", "symbol"]
    with pytest.raises(RustFallbackRefused, match="intraday base clock"):
        run_backtest(AdvancedStrategy(name="D", side="long", entry_setup="C > Daily(MA(C, 2))",
                                      exit_rule="BarsHeld >= 1"), daily, options={"core": "rust_only"})


@pytest.mark.parametrize("available", [True, False])
def test_daily_indicator_reads_the_runs_available_bar_option(available):
    # The daily MA is built with the run's indicator options, as the Python engine builds it.
    _same(_frame(True), {"rt_use_available_bars": available, "use_available_bars": available,
                         "rt_execution_warmup": False},
          entry_setup="C > Daily(MA(C, 2))")


def test_an_unused_weekly_library_item_without_daily_still_runs_on_rust():
    _same(options={"library": {"unused": "Weekly(H)"}}, entry_setup="C > O")


def test_daily_across_the_dst_fall_back_matches_python():
    # New York 5-minute bars over the November 2024 fall-back: sessions follow the source timezone on both cores
    days = ["2024-10-31", "2024-11-01", "2024-11-04", "2024-11-05", "2024-11-06"]
    dates = pd.DatetimeIndex([pd.Timestamp(f"{day} 09:35") + pd.Timedelta(minutes=5 * k)
                              for day in days for k in range(6)], tz="America/New_York")
    rng = np.random.default_rng(11)
    parts = []
    for symbol in ("AAA", "BBB"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        open_ = close * np.exp(rng.normal(0, 0.003, len(dates)))
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * 1.002, L=np.minimum(open_, close) * .998,
                                       C=close, V=rng.integers(100, 1000, len(dates)).astype(float)), index=index))
    frame = pd.concat(parts).sort_index()
    for setup in ("C > Daily(H) * .99", "C > Daily(MA(C, 2))"):
        _same(frame, entry_setup=setup)
