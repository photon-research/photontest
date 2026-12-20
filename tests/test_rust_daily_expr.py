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
    ("Extern(AAA, Daily(MA(C, 2))) > 0", {}, {}, "inside Extern"),
    ("Extern(AAA, trend) > 0", {"trend": "Daily(H)"}, {}, "inside Extern"),
    ("Extern(AAA, Weekly(C)) > 0", {}, {}, "inside Extern"),
    ("C > Daily(MA(C, 2))", {"c": "H"}, {}, "Library item named C"),
    ("C > Daily(H, n)", {"n": "1"}, {}, "Lag argument to daily"),
    ("C > TF(m1, C)", {}, {}, "lower than base"),
    ("C > Daily(Extern(AAA, C))", {}, {}, "Extern inside Daily"),
    ("C > Daily(ref) + 0", {"ref": "Extern(AAA, C)"}, {}, "Extern inside Daily"),
    ("C > Weekly(Extern(AAA, C), 0)", {}, {}, "Extern inside Daily"),
    ("C > reg", {"reg": "Daily\t(MA(C, 2))"}, {"rt_use_available_bars": False, "use_available_bars": False},
     "strict-window warm-up with Daily"),
    ("C > Daily(MA(C, 2))", {}, {"rt_use_available_bars": False, "use_available_bars": False},
     "strict-window warm-up with Daily"),
    ("C > Weekly(C, 0)", {}, {"rt_use_available_bars": False, "use_available_bars": False},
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
    with pytest.raises(RustFallbackRefused, match="daily base clock"):
        run_backtest(AdvancedStrategy(name="D", side="long", entry_setup="C > Daily(MA(C, 2))",
                                      exit_rule="BarsHeld >= 1"), daily, options={"core": "rust_only"})


@pytest.mark.parametrize("available", [True, False])
def test_daily_indicator_reads_the_runs_available_bar_option(available):
    # The daily MA is built with the run's indicator options, as the Python engine builds it.
    _same(_frame(True), {"rt_use_available_bars": available, "use_available_bars": available,
                         "rt_execution_warmup": False},
          entry_setup="C > Daily(MA(C, 2))")


def test_daily_beside_a_coarser_strategy_clock_or_a_data_clock_refuses():
    # [PY] prepares those clocks first and resolves the timeframe reads on the clock context's rows: not mirrored
    frame = _frame()
    frame.attrs.update(timeframe="5m")
    coarse = AdvancedStrategy(name="Coarse", side="long", decision_timeframe="1d", entry_setup="C > O",
                              exit_rule="BarsHeld >= 1")
    base = AdvancedStrategy(name="Base", side="long", entry_setup="C > Daily(H, 0)", exit_rule="BarsHeld >= 1")
    with pytest.raises(RustFallbackRefused, match="beside a strategy, Session or Data clock"):
        run_backtest([coarse, base], frame, options={**_OPTIONS, "core": "rust_only"})
    data = {"dd": {"expression": "C - O", "bar_size": "1d"}}
    with pytest.raises(RustFallbackRefused, match="beside a strategy, Session or Data clock"):
        run_backtest(base, frame, options={**_OPTIONS, "data_definitions": data, "core": "rust_only"})


def test_an_unused_weekly_library_item_without_daily_still_runs_on_rust():
    _same(options={"library": {"unused": "Weekly(H)"}}, entry_setup="C > O")


def test_an_unused_weekly_library_item_on_a_daily_clock_still_runs_on_rust():
    # Weekly() without Daily() on a refused shape stays unprepared, as before: only a read one is refused
    frame = _frame()
    daily = frame.groupby([frame.index.get_level_values("date").normalize().tz_localize(None),
                           frame.index.get_level_values("symbol")]).agg(
        dict(O="first", H="max", L="min", C="last", V="sum"))
    daily.index.names = ["date", "symbol"]
    strategy = AdvancedStrategy(name="D", side="long", entry_setup="C > O", exit_rule="BarsHeld >= 1")
    result = run_backtest(strategy, daily, options={"core": "rust_only", "library": {"unused": "Weekly(H)"}})
    assert result["core_path"] == "rust"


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


# -- Weekly()/Hourly()/TF(), lag 0 and a Data item beside them: the Rust core reads the Python engine's prepared
# columns (one value per base row), so every trade, exit piece and curve is equal ----------------------------------

_TF_OPTIONS = dict(timeframe="1h", time_index_guard="off", liquidate_on_end=True)


def _hourly_panel(kind, days=45, symbols=("AAA", "BBB", "REF"), missing=False, seed=5):
    """``equity``: New York hourly bars labelled at their close (10:30 ... 15:30 and 16:00), across the March DST
    change; ``crypto``: 24h UTC hourly bars labelled at their start."""
    if kind == "equity":
        dates = pd.DatetimeIndex([pd.Timestamp(f"{day.date()} 10:30") + pd.Timedelta(hours=k)
                                  for day in pd.bdate_range("2024-03-01", periods=days) for k in range(6)]
                                 + [pd.Timestamp(f"{day.date()} 16:00")
                                    for day in pd.bdate_range("2024-03-01", periods=days)]).sort_values()
        dates = dates.tz_localize("America/New_York")
    else:
        dates = pd.date_range("2024-03-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in symbols:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(dates))))
        open_ = close * np.exp(rng.normal(0, 0.002, len(dates)))
        index = pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, len(dates))),
                                       L=np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, len(dates))), C=close,
                                       V=rng.integers(100, 1000, len(dates)).astype(float)), index=index))
    frame = pd.concat(parts).sort_index()
    if missing:  # BBB misses a mid-session bar, a session's first bar and a whole day's bars on the 24h panel
        drop = [(dates[k], "BBB") for k in (40, 7 * 9)] + [(dates[k], "BBB") for k in range(24 * 9, 24 * 10)
                                                             if kind == "crypto"]
        frame = frame.drop(drop)
    frame.attrs.update(timeframe="1h", bar_label="close" if kind == "equity" else "start")
    return frame


def _panel_options(kind):
    return {**_TF_OPTIONS, **({"bar_label": "close"} if kind == "equity" else {"market": "crypto", "bar_label": "start"})}


def _strict(frame, options, **fields):
    from photontest.engine.rust.compare import compare_results

    def build():
        return AdvancedStrategy(**{"name": "TFRead", "side": "long", "exit_rule": "BarsHeld >= 3", "qty_type": "shares",
                                   "quantity": 10, "max_positions": 2, **fields})

    reference = run_backtest(build(), frame, options={**options, "core": "python"})
    candidate = run_backtest(build(), frame, options={**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    assert reference["trades"], "the case must trade"
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    return reference["trades"]


_TF_SHAPES = [
    "Daily(C, 0) > Daily(C, 1)",
    "C > Weekly(MA(C, 4))",
    "RSI(2) < TF(h4, RSI(2))",
    "C > Daily(MA(C, 3), 0)",
    "Weekly(H, 0) > Weekly(H) & C > O",
    "C > Hourly(H, 2) & C > Daily(L, 0) * 1.004",
    "TF(h4, C, 0) > TF(h4, O, 0) & C < Daily(H, 0.5) * 0.997",
]


@pytest.mark.parametrize("kind", ["equity", "crypto"])
@pytest.mark.parametrize("setup", _TF_SHAPES)
@pytest.mark.parametrize("missing", [False, True])
def test_timeframe_reads_match_python_on_hourly_panels(kind, setup, missing):
    _strict(_hourly_panel(kind, missing=missing), _panel_options(kind), entry_setup=setup)


@pytest.mark.parametrize("kind", ["equity", "crypto"])
def test_timeframe_reads_in_library_items_and_exit_fields_match_python(kind):
    _strict(_hourly_panel(kind), {**_panel_options(kind), "library": {"trend": "Daily(C, 0) > Weekly(MA(C, 2))",
                                                                      "fast": "TF(h4, RSI(2), 0)"}},
            entry_setup="trend & fast < 50", exit_rule="fast > 70 | BarsHeld >= 6")


@pytest.mark.parametrize("setup", ["C >= Hourly(H, 0) * 0.999 & C > O", "C > Hourly(MA(C, 2))",
                                   "C >= TF(m15, C, 0) * 0.999 & C < TF(m15, H, 0) & C > O",
                                   "C >= Daily(C, 0) * 0.999 & C > O"])
def test_sub_daily_reads_on_five_minute_bars_match_python(setup):
    _strict(_frame(True), dict(_OPTIONS), entry_setup=setup)


@pytest.mark.parametrize("kind", ["equity", "crypto"])
def test_daily_beside_a_data_item_has_the_same_outcome_on_both_cores(kind):
    # A Data item puts an intraday run on a Data clock: where [PY] rejects the timeframe form, Rust refuses too
    options = {**_panel_options(kind), "data_definitions": {"gap": {"expression": "C - O"}}}
    setup = "Daily(C) > Daily(MA(C, 3)) & gap > 0"
    strategy = AdvancedStrategy(name="TFRead", side="long", entry_setup=setup, exit_rule="BarsHeld >= 3",
                                qty_type="shares", quantity=10, max_positions=2)
    try:
        run_backtest(strategy, _hourly_panel(kind), options={**options, "core": "python"})
    except ValueError:
        with pytest.raises((ValueError, RustFallbackRefused)):
            run_backtest(strategy, _hourly_panel(kind), options={**options, "core": "rust_only"})
        return
    try:
        _strict(_hourly_panel(kind), options, entry_setup=setup)
    except RustFallbackRefused as exc:  # or a named refusal of the Data clock
        assert "beside a strategy, Session or Data clock" in str(exc)


def test_hourly_dip_shape_on_a_prebuilt_cache_matches_python():
    # an hourly ETF dip book: a daily trend filter, a short RSI dip and a limit entry, on a prebuilt cache
    from photontest.engine.run import coerce_to_cache

    cache = coerce_to_cache(_hourly_panel("equity", days=60))
    options = {**_panel_options("equity"), "use_prev_bar_for_entries": True, "price_on_market": "open"}
    _strict(cache, options, entry_setup="Daily(C) > Daily(MA(C, 20)) & RSI(2) < 30", setup_score="-RSI(2)",
            entry_limit="C - 0.5 * ATR(14)")


@pytest.mark.parametrize("setup", ["SessionBarNum >= 2 & C > Daily(MA(C, 2), 0)", "C >= Daily(H, 0) * 0.999",
                                   "C > Weekly(L, 0) * 1.01", "C < TF(h4, MA(C, 2), 0)"])
def test_a_later_bar_does_not_change_earlier_forming_period_reads(setup):
    # No look-ahead at lag 0: the forming period holds the bars up to the decision bar only. A spike on a session's
    # last bar leaves every entry decided before it unchanged, on both cores.
    frame = _hourly_panel("equity")
    dates = frame.index.get_level_values("date").unique()
    spike = len(dates) - 7 * 4 - 1  # the last bar of a session four sessions before the end
    before = _strict(frame, _panel_options("equity"), entry_setup=setup)
    frame.loc[(dates[spike], "AAA"), ["H", "C"]] = 1_000.0
    frame.loc[(dates[spike], "AAA"), "L"] = 1.0
    after = _strict(frame, _panel_options("equity"), entry_setup=setup)
    assert [(t["symbol"], t["entry_date"]) for t in after if t["entry_date"] <= spike] == \
        [(t["symbol"], t["entry_date"]) for t in before if t["entry_date"] <= spike]


def test_same_bar_open_entry_reading_a_forming_period_is_rejected_on_both_cores():
    # An entry filled at the signal bar's open may not read that bar's high: the checks read the formula as written,
    # not the prepared column's name ([PY] compiler.same_bar_entry_unopened_fields, Wave Q4)
    options = {**_panel_options("equity"), "use_prev_bar_for_entries": False}
    strategy = AdvancedStrategy(name="TFRead", side="long", entry_setup="Daily(H, 0) > Daily(H, 1)",
                                exit_rule="BarsHeld >= 3", qty_type="shares", quantity=10)
    with pytest.raises(ValueError, match="look-ahead"):
        run_backtest(strategy, _hourly_panel("equity"), options={**options, "core": "python"})
    with pytest.raises(RustFallbackRefused, match="requires explicit EntryTime"):
        run_backtest(strategy, _hourly_panel("equity"), options={**options, "core": "rust_only"})


def test_price_round_reading_a_forming_period_takes_the_previous_bar_as_on_python():
    # [PY] compiler.py Wave Q3: a PriceRound that may read the bar's own H/L/C takes the previous observed bar's step
    _strict(_hourly_panel("equity"), _panel_options("equity"), entry_setup="C > O & RSI(2) < 40",
            entry_limit="C * 0.999", price_round="Daily(C, 0) / 2000")


def test_slippage_reading_a_forming_period_refuses_unless_every_fill_is_at_a_close():
    with pytest.raises(RustFallbackRefused, match="Slippage formula reading the fill bar"):
        _trades("rust_only", _hourly_panel("equity"), _panel_options("equity"), entry_setup="C > O",
                slippage="Daily(H, 0) * 0.00001")


def test_fill_bar_quantity_reading_a_forming_period_refuses():
    # [PY] compiler.py Wave D5 refuses a fill-bar quantity that may read the fill bar's H/L/C/V
    with pytest.raises(RustFallbackRefused, match="fill_bar quantity reading the fill bar"):
        _trades("rust_only", _hourly_panel("equity"),
                {**_panel_options("equity"), "entry_quantity_expr_timing": "fill_bar"}, entry_setup="C > O",
                quantity_expr="1000 / Daily(H, 0)")


def test_a_moving_average_over_a_timeframe_read_matches_python():
    _strict(_hourly_panel("equity"), _panel_options("equity"), entry_setup="C > MA(Daily(C), 3)")


@pytest.mark.parametrize("setup", ["C > Highest(Weekly(H), 3)", "C > Lowest(Daily(L, 0), 2)"])
def test_highest_or_lowest_of_a_timeframe_read_is_rejected_on_both_cores(setup):
    # [PY] compiler.py lowers Highest(x, n) of a prepared column to an indicator name it never builds ("Unknown
    # variable 'highest___TF_...'"), so the run fails there; Rust refuses it by name
    from photontest.expr_eval import ExpressionError

    frame, options = _hourly_panel("equity"), _panel_options("equity")
    strategy = AdvancedStrategy(name="TFRead", side="long", entry_setup=setup, exit_rule="BarsHeld >= 3",
                                qty_type="shares", quantity=10, max_positions=2)
    with pytest.raises(ExpressionError, match="Unknown variable"):
        run_backtest(strategy, frame, options={**options, "core": "python"})
    with pytest.raises(RustFallbackRefused, match="over a Daily"):
        run_backtest(strategy, frame, options={**options, "core": "rust_only"})


def test_percentrank_of_a_timeframe_read_refuses_on_rust():
    # compiler.py lowers PercentRank(x, n) of a prepared column the same way as Highest: refused, not proven
    with pytest.raises(RustFallbackRefused, match="over a Daily"):
        _trades("rust_only", _hourly_panel("equity"), _panel_options("equity"),
                entry_setup="PercentRank(Daily(C), 5) > 50")


@pytest.mark.parametrize("kind", ["equity", "crypto"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("setup", ["#Avg(Daily(C, 0)) < C & C > O", "#Rank(Weekly(C)) <= 2 & C > O",
                                   "#Avg(Daily(V)) > V * 6"])
def test_cross_sectional_timeframe_reads_match_python(kind, missing, setup):
    # Both cores count a symbol in a row only where it has a bar ([PY] is_in_universe = a finite close)
    _strict(_hourly_panel(kind, missing=missing), _panel_options(kind), entry_setup=setup)


@pytest.mark.parametrize("kind", ["equity", "crypto"])
def test_an_offset_of_a_timeframe_read_matches_python_on_a_full_panel(kind):
    _strict(_hourly_panel(kind), {**_panel_options(kind), "library": {"x": "Daily(C, 0) + 0"}},
            entry_setup="C > x[1] & C > O")


@pytest.mark.parametrize("setup,library", [("C > MA(Daily(C), 3)", {}), ("C > x[1] & C > O", {"x": "Daily(C) + 0"}),
                                           ("#Count(Daily(V), C > 0) > 1 & C > O", {}),
                                           ("#Count(1, IsNaN(Daily(C))) > 1 & C > O", {}),
                                           ("C > peak", {"peak": "MA(Weekly(H, 0), 2)"})])
def test_history_of_a_timeframe_read_on_a_panel_with_missing_bars_refuses(setup, library):
    # [PY] fills a symbol's rows without a bar with its period's value, so an offset, a window or a filtered #
    # aggregate over the dense matrix reads rows the core (a symbol's own bars) does not have
    with pytest.raises(RustFallbackRefused, match="on a panel with missing bars"):
        _trades("rust_only", _hourly_panel("equity", missing=True), {**_panel_options("equity"), "library": library},
                entry_setup=setup)


def test_highest_of_a_library_alias_of_a_timeframe_read_refuses_on_rust():
    with pytest.raises(RustFallbackRefused, match="over a Daily"):
        _trades("rust_only", _hourly_panel("equity"), {**_panel_options("equity"), "library": {"x": "Daily(C)"}},
                entry_setup="C > Highest(x, 3)")


def test_a_library_window_over_a_timeframe_read_still_runs_on_rust():
    # a Library item's window is post-processed by [PY] and runs there; Rust runs it as before this change
    _strict(_hourly_panel("equity"), {**_panel_options("equity"), "library": {"x": "Daily(C)", "peak": "Highest(x, 3)"}},
            entry_setup="C > peak & C > O")


def test_a_filtered_aggregate_of_prices_with_a_timeframe_filter_runs_on_a_gappy_panel():
    # the value C is missing on a symbol's missing rows on both cores, so the timeframe filter does not matter there
    _strict(_hourly_panel("equity", missing=True), _panel_options("equity"),
            entry_setup="#Count(C, Daily(C) > 0) > 1 & C > O & C > Daily(C)")
