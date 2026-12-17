"""Codex review of stage C (the producer plan): one smallest case per finding, Rust against core python exactly.

Each case runs both cores and requires the same outcome: the same trades (entry and exit dates, prices, shares) and
final equity by ==, or the same error. A Rust refusal is allowed (the Python engine then runs the case);
`ON_RUST` lists the cases that must also stay on the Rust core.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

RT = {"allocator_mode": "realtest", "liquidate_on_end": True, "rt_execution_warmup": False}


def S(**fields):
    base = dict(name="S", side="long", exit_rule="bars_held >= 1", qty_type="percent", quantity=0.2, max_positions=3)
    return AdvancedStrategy(**{**base, **fields})


def panel(rows=30, freq="D", starts=None, missing=None, symbols=("AAA", "BBB"), timeframe=None):
    dates = pd.date_range("2024-01-01", periods=rows, freq=freq)
    frames = []
    for i, symbol in enumerate(symbols):
        start = (starts or {}).get(symbol, 0)
        k = np.arange(rows - start)
        c = 30 + .17 * k + 2.3 * np.sin(k * .71 + i)
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": c + .13, "H": c + 1.1, "L": c - .9, "C": c,
                          "V": 1000. + k})
        frames.append(f.drop(index=[m for m in (missing or {}).get(symbol, []) if m < len(f)]))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    if timeframe:
        frame.attrs.update(timeframe=timeframe, bar_label="start")
    return frame


def _outcome(strategies, frame, options, core):
    try:
        result = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": core})
    except Exception as exc:  # noqa: BLE001 - both engines must raise the same error
        return ("error", type(exc).__name__, str(exc)), None
    rows = result if isinstance(result, list) else [result]
    trades = sorted((str(row.get("strategy_name")), t["symbol"], str(t.get("entry_date")), str(t.get("exit_date")),
                     float(t["entry_price"]), float(t["exit_price"]), float(t["shares"]))
                    for row in rows for t in row["trades"])
    equity = [float(row["equity_curve"][-1]) if row.get("equity_curve") is not None and len(row["equity_curve"])
              else None for row in rows]
    return ("ok", trades, equity), rows[0].get("core_path")


def same_as_python(strategies, frame, options, on_rust=False):
    python, _ = _outcome(strategies, frame, options, "python")
    rust, path = _outcome(strategies, frame, options, "rust")
    assert rust == python, (python[:2] if python[0] == "error" else len(python[1]),
                            rust[:2] if rust[0] == "error" else len(rust[1]), path)
    if on_rust:
        assert path == "rust", path
    return python


def hourly_days(days=8, hours=(0, 1, 2, 3)):
    stamps = [pd.Timestamp("2024-01-01") + pd.Timedelta(days=d, hours=h) for d in range(days) for h in hours]
    frames = []
    for i, symbol in enumerate(("AAA", "BBB")):
        k = np.arange(len(stamps))
        c = 30 + .17 * k + 2.3 * np.sin(k * .71 + i)
        frames.append(pd.DataFrame({"date": stamps, "symbol": symbol, "O": c + .13, "H": c + 1.1, "L": c - .9,
                                    "C": c, "V": 1000. + k}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


def named_mixed(missing_a_day=True):
    ends = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z" for day in (6, 7, 8, 9)
                             for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))])
    frames = []
    for i, symbol in enumerate(("A", "B")):
        k = np.arange(len(ends))
        c = 100 + 3 * i + k + np.sin(k)
        f = pd.DataFrame({"date": ends, "symbol": symbol, "O": c, "H": c + 1, "L": c - 1, "C": c, "V": 100. + k})
        if symbol == "A" and missing_a_day:
            f = f[f["date"].dt.day != 7]
        frames.append(f)
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


CASES = {
    # 1: a raw lag on the producer before a symbol lists (Raw = 7 on BBB's prelisting rows in [PY])
    "f1_prelisting_lag": lambda: same_as_python(
        [S(entry_setup="Lagged == 7")], panel(starts={"BBB": 2}),
        {**RT, "data_definitions": {"Raw": {"expression": "NoNaN(C, 7)", "bar_size": "1d"},
                                    "Lagged": {"expression": "Raw[1]", "bar_size": "1d"}}}),
    # 2a: a producer symbol Extern on a day the symbol has no bar (nan on both cores, RealTest guide 13158)
    "f2_extern_gap": lambda: same_as_python(
        [S(entry_setup="X == 7")], panel(missing={"AAA": [5, 6, 12]}),
        {**RT, "data_definitions": {"X": {"expression": 'Extern("AAA", NoNaN(C, 7))', "bar_size": "1d"}}}),
    # 2b: a cross-sectional operand inside a producer Extern ([PY] rejects it)
    "f2_extern_rank": lambda: same_as_python(
        [S(entry_setup="X > 0")], panel(),
        {**RT, "data_definitions": {"X": {"expression": 'Extern("AAA", #Rank(C))', "bar_size": "1d"}}}),
    # 3: Daily requests on a Session whose windows differ per symbol
    "f3_mixed_session": lambda: same_as_python(
        [S(entry_setup="Lagged == 7")], named_mixed(),
        {**RT, "timeframe": "30m", "sessions": {"mixed": "08:00 - 11:00, A 08:00 - 09:30"},
         "data_definitions": {"Raw": {"expression": "NoNaN(C, 7)", "bar_size": "1d", "session": "mixed"},
                              "Lagged": {"expression": "Raw[1]", "bar_size": "1d", "session": "mixed"}}}),
    # 4: a constant hourly request read by a native Daily clock (short sessions publish on the next session)
    "f4_constant_cross_clock": lambda: same_as_python(
        [S(entry_setup="X == 1")], hourly_days(),
        {**RT, "timeframe": "1h", "bars_per_session": 24,
         "data_definitions": {"X": {"expression": "Extern(~Hourly, 1)", "bar_size": "1d"}}}),
    # 5: an hourly producer period with no source row inside one logical session (across UTC midnight)
    "f5_midnight_hole": lambda: same_as_python(
        [S(entry_setup="NoNaN(C[1], 0) > 0")], hourly_days(days=6, hours=(22, 23, 25, 26)),
        {**RT, "timeframe": "1h", "session_boundary_time": "17:00",
         "data_definitions": {"Unused": {"expression": "1", "bar_size": "1h"}}}),
    # 6a: same-clock PercentRank on closes 1, 3, 4, 2 (about 33.333333333333336 in [PY])
    "f6_percentrank": lambda: same_as_python(
        [S(entry_setup="X > 33.333333")], _closes([1, 3, 4, 2, 1, 3, 4, 2, 1, 3]),
        {**RT, "data_definitions": {"X": {"expression": "PercentRank(C, 4)", "bar_size": "1d"}}}),
    # 6b: a weekly Data EMA on a daily test (float64 in [PY])
    "f6_weekly_ema": lambda: same_as_python(
        [S(entry_setup="X > 3.16666670")], _closes([1] * 5 + [2] * 5 + [4] * 5 + [4] * 5, freq="B"),
        {**RT, "data_definitions": {"X": {"expression": "EMA(C, 2)", "bar_size": "1w"}}}),
    # 6c: a weekly rt_ma with an available-bar count, Library availability off
    "f6_weekly_rt_ma_count": lambda: same_as_python(
        [S(entry_setup="X == 10")], _closes([10] * 30, freq="B"),
        {**RT, "rt_library_use_available_bars": False,
         "data_definitions": {"X": {"expression": "rt_ma(C, Min(BarNum, 3))", "bar_size": "1w"}}}),
    # 7: Clamp on a producer propagates NaN in [PY]
    "f7_producer_clamp": lambda: same_as_python(
        [S(entry_setup="X > 0")], panel(),
        {**RT, "data_definitions": {"X": {"expression": "Clamp(C, 5, NaN)", "bar_size": "1d"}}}),
    # 8: a valid Library window over a Data source (unused)
    "f8_library_data_source": lambda: same_as_python(
        [S(entry_setup="C > O")], panel(),
        {**RT, "library": {"Top": "Highest(X, 3)"}, "data_definitions": {"X": {"expression": "C * 2",
                                                                              "bar_size": "1d"}}}),
    # 9a: an unused Library Sum whose Data count varies ([PY] raises)
    "f9_varying_count": lambda: same_as_python(
        [S(entry_setup="C > 0")], panel(),
        {**RT, "library": {"Check": "Sum(C, Window)"},
         "data_definitions": {"Window": {"expression": "BarNum", "bar_size": "1d"}}}),
    # 9b: an unused Library timeframe Extern of an unknown name ([PY] raises)
    "f9_unused_extern": lambda: same_as_python(
        [S(entry_setup="C > 0")], panel(), {**RT, "library": {"Check": "Extern(~Daily, BogusName)"}}),
    # 10: E.4: only a tracker binds a clock; the real strategy keeps its float32 static entry limit
    "f10_tracker_only": lambda: same_as_python(
        [S(entry_setup="C > 0", entry_limit="C - L"),
         S(name="T", entry_setup="Extern(~Daily, C) > 0", is_tracker=True)], _tiny_limit_frame(),
        {**RT, "timeframe": "1h"}),
    # 11a: a Daily strategy on hourly data with a clock-aware EntrySkipEachBar
    "f11_each_bar_daily": lambda: same_as_python(
        [S(entry_setup="C > O", decision_timeframe="1d", entry_skip="X < 0", entry_skip_each_bar=True,
           entry_time="next_open")],
        panel(rows=96, freq="h", missing={"AAA": [30, 31, 55]}, timeframe="1h"),
        {**RT, "timeframe": "1h", "bars_per_session": 24,
         "data_definitions": {"X": {"expression": "NoNaN(C, 7)", "bar_size": "1h"}}}),
    # 11b: a Daily selector contract on hourly data ([PY] builds the selector snapshots from it)
    "f11_selector": lambda: same_as_python([_selected()], _selector_frame(), {**RT, "timeframe": "1h",
                                                                            "bars_per_session": 3}),
    # 12a: DailySetup alone on an hourly test (no Data item, no timeframe Extern)
    "f12_daily_setup_alone": lambda: same_as_python(
        [S(entry_setup="C > EMA(C, 3)", daily_setup="C > 0")], panel(rows=96, freq="h", timeframe="1h"),
        {**RT, "timeframe": "1h"}),
    # 12b: a literal DailySetup still needs a previous completed session in [PY]
    "f12_daily_setup_true": lambda: same_as_python(
        [S(entry_setup="C > O", daily_setup="True")], panel(rows=96, freq="h", timeframe="1h"),
        {**RT, "timeframe": "1h"}),
}


def _closes(values, freq="D"):
    dates = pd.date_range("2024-01-01", periods=len(values), freq=freq)
    frames = []
    for i, symbol in enumerate(("AAA", "BBB")):
        c = np.asarray(values, dtype=float) + (0 if i == 0 else 0.5)
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": c, "H": c + .5, "L": c - .5, "C": c,
                                    "V": 1000.}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _selected():
    strategy = S(name="selected", decision_timeframe="1d", entry_setup="True", exit_rule="False", max_positions=1)
    from photontest.selectors.contracts import build_strategy_selector_scope_id
    strategy._selector_contract = {"universe": "is_in_universe", "score": "C[1]", "top_n": 1, "freeze_time": "11:00",
                                   "scope_id": build_strategy_selector_scope_id("selected", 0), "scope_kind": "strategy"}
    return strategy


def _selector_frame():
    ends = pd.DatetimeIndex([f"2025-01-{day:02d} {hour:02d}:00Z" for day in (6, 7, 8, 9) for hour in (9, 10, 11)])
    frames = []
    for i, symbol in enumerate(("A", "B")):
        c = np.asarray([101, 102, 103, 201, 202, 203, 301, 302, 303, 401, 402, 403], dtype=float) + 50 * i
        frames.append(pd.DataFrame({"date": ends, "symbol": symbol, "O": c, "H": c, "L": c, "C": c, "V": 100.}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _tiny_limit_frame():
    frame = panel(rows=72, freq="h", timeframe="1h")
    frame.loc[(slice(None), "AAA"), ["O", "H", "C"]] = 1.0000001192092896
    frame.loc[(slice(None), "AAA"), "L"] = 3e-8
    return frame


@pytest.mark.parametrize("case", list(CASES))
def test_review_case_matches_python(case):
    CASES[case]()


def test_recursive_producer_item_missing_before_listing_runs_on_rust():
    # a lagged recursive Data item that keeps a missing self missing (crypto book v2.6 ATHC) is missing before a symbol
    # lists in [PY] too: the prelisting refusal does not apply
    same_as_python([S(entry_setup="C > Ath[1]")], panel(starts={"BBB": 4}),
                   {**RT, "data_definitions": {"Ath": {"expression": "if(bar_num == 1 or C > Ath[1], C, Ath[1])",
                                                       "bar_size": "1d"}}}, on_rust=True)
