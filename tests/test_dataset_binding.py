"""Catalog datasets: ``bind_datasets`` (the one read rule) and ``StoreValue(name, field)`` through every entry point.

The provider is a small in-memory fake with the FlexData interface (``datasets()``,
``get_dataset(...)`` filtered on ``time_end``, and optionally ``dataset_coverage(...)``).
Strategy-level cases run on both cores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest.data_sources.datasets as datasets
from photontest.data_sources.datasets import DatasetBinding, bind_datasets, column_name, resolve_binding

CORES = ("python", "rust_only")
PREMIUM = column_name("premium_1h", "close")


class FakeProvider:
    def __init__(self, rows, frames, coverage=None):
        self.rows, self.frames, self.calls = rows, frames, []
        if coverage is not None:  # FlexData's dataset_coverage: {name: {symbol: (start, end, missing_days)}}
            self.dataset_coverage = lambda name, symbols=None: {
                symbol: bounds for symbol, bounds in coverage[name].items() if symbols is None or symbol in symbols}

    def datasets(self):
        return [dict(row) for row in self.rows]

    def get_dataset(self, name, symbols=None, start=None, end=None, fields=None):
        self.calls.append((name, tuple(symbols or ()), start, end, tuple(fields or ())))
        frame = self.frames[name]
        if symbols is not None:
            frame = frame[frame["symbol"].isin(symbols)]
        # FlexData filters on time_end, both bounds inclusive.
        if start is not None:
            frame = frame[frame["time_end"] >= pd.Timestamp(start)]
        if end is not None:
            frame = frame[frame["time_end"] <= pd.Timestamp(end)]
        return frame.reset_index(drop=True)


def _row(name, kind, cadence, max_age, fields, publish_delay="0h"):
    return {"name": name, "time_kind": kind, "cadence": cadence, "max_age": max_age, "publish_delay": publish_delay,
            "fields": list(fields)}


def _records(times, symbol, **fields):
    times = pd.DatetimeIndex(pd.to_datetime(times))
    return pd.DataFrame({"time_end": times, "available_at": times, "symbol": symbol, **fields})


def _frame(labels, symbols=("AAA",), close=1.0):
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(pd.to_datetime(labels)), list(symbols)],
                                       names=["date", "symbol"])
    return pd.DataFrame({"O": close, "H": close, "L": close, "C": close, "V": 1.0}, index=index)


def _bound(frame, provider, requests, **clock):
    return bind_datasets(frame, resolve_binding(requests, provider), clock, provider)


def _hourly_premium(start="2025-01-01 00:00", periods=60, symbols=("AAA",)):
    """premium_1h rows: the hour ending at t has close = the hour index of t (so a read names its row)."""
    ends = pd.date_range(start, periods=periods, freq="h") + pd.Timedelta(hours=1)
    return pd.concat([_records(ends, symbol, close=np.arange(1.0, periods + 1), open=np.zeros(periods))
                      for symbol in symbols], ignore_index=True)


def _premium_provider(**kwargs):
    return FakeProvider([_row("premium_1h", "interval", "1h", "1h", ["open", "close"])],
                        {"premium_1h": _hourly_premium(**kwargs)})


# -- the read rule -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("label,first_bar", [("start", "2025-01-01 10:00"), ("end", "2025-01-01 11:00")])
def test_hourly_record_is_first_read_at_the_close_of_the_bar_ending_at_its_end(label, first_bar):
    provider = FakeProvider([_row("premium_1h", "interval", "1h", "1h", ["close"])],
                            {"premium_1h": _records(["2025-01-01 11:00"], "AAA", close=[7.0])})
    frame = _frame(pd.date_range("2025-01-01 08:00", periods=6, freq="h"))
    out = _bound(frame, provider, [("premium_1h", "close")], timeframe="1h", bar_label=label)
    values = out[PREMIUM].droplevel(1)
    assert values.loc[pd.Timestamp(first_bar)] == 7.0
    assert values.dropna().index.tolist() == [pd.Timestamp(first_bar)]  # max_age 1h: one bar only


def test_hourly_dataset_on_ten_minute_bars():
    provider = _premium_provider()
    frame = _frame(pd.date_range("2025-01-01 10:10", "2025-01-01 11:00", freq="10min"))
    out = _bound(frame, provider, [("premium_1h", "close")], timeframe="10m", bar_label="end")
    values = out[PREMIUM].droplevel(1)
    # The row ending 10:00 (close 10) for the bars ending 10:10 to 10:50; the row ending 11:00 at 11:00.
    assert values.tolist() == [10.0] * 5 + [11.0]


def test_shifted_daily_bar_reads_the_hour_before_its_close():
    provider = _premium_provider(start="2025-01-02 20:00", periods=8)
    frame = _frame(["2025-01-02"])
    out = _bound(frame, provider, [("premium_1h", "close")], timeframe="1d", bar_offset_minutes=-40)
    # Day 2025-01-02 ends 23:20: it reads the 22:00-23:00 row (close 3), not 23:00-24:00 (close 4).
    assert out[PREMIUM].iloc[0] == 3.0


def test_point_dataset_reads_exactly_the_hour_end_reading():
    stamps = pd.date_range("2025-01-01 08:00", "2025-01-01 12:00", freq="5min")
    stamps = stamps[stamps != pd.Timestamp("2025-01-01 11:00")]  # the 11:00 reading is missing
    provider = FakeProvider([_row("metrics_5m", "point", "5min", "5min", ["oi"])],
                            {"metrics_5m": _records(stamps, "AAA", oi=np.arange(len(stamps), dtype=float))})
    frame = _frame(pd.date_range("2025-01-01 09:00", "2025-01-01 12:00", freq="h"))
    out = _bound(frame, provider, [("metrics_5m", "oi")], timeframe="1h", bar_label="end")
    values = out[column_name("metrics_5m", "oi")].droplevel(1)
    position = {stamp: i for i, stamp in enumerate(stamps)}
    assert values.loc["2025-01-01 09:00"] == position[pd.Timestamp("2025-01-01 09:00")]
    assert values.loc["2025-01-01 10:00"] == position[pd.Timestamp("2025-01-01 10:00")]
    assert np.isnan(values.loc["2025-01-01 11:00"])  # 10:55 is older than max_age
    assert values.loc["2025-01-01 12:00"] == position[pd.Timestamp("2025-01-01 12:00")]


def test_event_dataset_lands_on_the_first_bar_ending_after_it():
    events = _records(["2025-01-01 08:00", "2025-01-01 10:20", "2025-01-01 10:40", "2025-01-01 16:00"], "AAA",
                      rate=[1.0, 2.0, 3.0, 4.0])
    provider = FakeProvider([_row("funding", "event", None, None, ["rate"])], {"funding": events})
    frame = _frame(pd.date_range("2025-01-01 06:00", "2025-01-01 19:00", freq="h"))
    out = _bound(frame, provider, [("funding", "rate")], timeframe="1h", bar_label="end")
    values = out[column_name("funding", "rate")].droplevel(1)
    assert np.isnan(values.loc["2025-01-01 08:00"])  # the 08:00 settlement is not visible to the bar ending 08:00
    assert values.loc["2025-01-01 09:00"] == 1.0
    assert values.loc["2025-01-01 10:00"] == 0.0  # covered, no event
    assert values.loc["2025-01-01 11:00"] == 5.0  # two events in one bar sum
    assert values.loc["2025-01-01 17:00"] == 4.0
    assert values.loc["2025-01-01 06:00":"2025-01-01 08:00"].isna().all()  # before the coverage
    assert values.loc["2025-01-01 18:00":].isna().all()  # after it


def _funding(times, coverage=None):
    events = _records(times, "AAA", rate=np.arange(1.0, len(times) + 1))
    return FakeProvider([_row("funding", "event", "settlement", None, ["rate"])], {"funding": events},
                        None if coverage is None else {"funding": coverage})


def test_event_inside_a_missing_bar_is_read_by_no_bar():
    labels = pd.date_range("2025-01-01 06:00", "2025-01-01 12:00", freq="h").drop(pd.Timestamp("2025-01-01 09:00"))
    out = _bound(_frame(labels), _funding(["2025-01-01 06:30", "2025-01-01 08:30", "2025-01-01 11:30"]),
                 [("funding", "rate")], timeframe="1h", bar_label="end")
    values = out[column_name("funding", "rate")].droplevel(1)
    # The 08:30 event falls in the missing bar 08:00-09:00: it does not spill into the bar ending 10:00.
    assert values.loc["2025-01-01 07:00"] == 1.0 and values.loc["2025-01-01 10:00"] == 0.0
    assert values.loc["2025-01-01 12:00"] == 3.0


def test_provider_coverage_decides_zero_and_a_later_event_changes_no_earlier_bar():
    labels = pd.date_range("2025-01-01 06:00", "2025-01-02 06:00", freq="h")
    coverage = {"AAA": (pd.Timestamp("2025-01-01 08:00"), pd.Timestamp("2025-01-01 20:00"), [])}
    early = _bound(_frame(labels), _funding(["2025-01-01 08:00"], coverage), [("funding", "rate")],
                   timeframe="1h", bar_label="end")
    later = _bound(_frame(labels), _funding(["2025-01-01 08:00", "2025-01-01 16:00"], coverage),
                   [("funding", "rate")], timeframe="1h", bar_label="end")
    column = column_name("funding", "rate")
    a, b = early[column].droplevel(1), later[column].droplevel(1)
    assert a.loc["2025-01-01 09:00"] == 1.0 and a.loc["2025-01-01 10:00"] == 0.0  # covered without an event
    assert a.loc[:"2025-01-01 16:00"].equals(b.loc[:"2025-01-01 16:00"])
    assert a.loc[:"2025-01-01 08:00"].isna().all() and a.loc["2025-01-01 22:00":].isna().all()  # outside coverage
    # A missing day is NaN, and a symbol the coverage does not name has none.
    gap = {"AAA": (pd.Timestamp("2025-01-01 00:00"), pd.Timestamp("2025-01-02 06:00"), [pd.Timestamp("2025-01-02").date()])}
    out = _bound(_frame(labels, symbols=("AAA", "BBB")), _funding(["2025-01-01 08:00"], gap), [("funding", "rate")],
                 timeframe="1h", bar_label="end")
    values = out[column].xs("AAA", level=1)
    assert values.loc["2025-01-01 23:00"] == 0.0 and values.loc["2025-01-02 01:00":].isna().all()
    assert values.loc["2025-01-02 00:00"] == 0.0  # the bar 23:00-24:00 lies on the covered day
    assert out[column].xs("BBB", level=1).isna().all()


def test_fetch_window_keeps_a_record_published_after_its_time():
    # max_age 30 days, published one hour after time_end: the record ending 30 days and 20 minutes before the
    # first 10-minute bar starts is first known 30 days minus 40 minutes before it, so fresh at that bar's close.
    first = pd.Timestamp("2025-03-01")
    stamp = first - pd.Timedelta(days=30, minutes=20)
    records = pd.DataFrame({"time_end": [stamp], "available_at": [stamp + pd.Timedelta(hours=1)], "symbol": "AAA",
                            "cap": [5.0]})
    provider = FakeProvider([_row("market_cap", "point", "1d", "30D", ["cap"], publish_delay="1h")],
                            {"market_cap": records})
    out = _bound(_frame([first]), provider, [("market_cap", "cap")], timeframe="10m", bar_label="start")
    assert out[column_name("market_cap", "cap")].iloc[0] == 5.0


@pytest.mark.parametrize("labels,timeframe,message", [
    (pd.date_range("2025-01-01 00:00", periods=48, freq="h"), "1d", "more than one bar on 2025-01-01"),
    (pd.date_range("2025-01-01 00:00", periods=48, freq="10min"), "1h", "usually 0 days 00:10:00 apart"),
    (pd.date_range("2025-01-01", periods=10, freq="D"), "1h", "usually 1 days 00:00:00 apart"),
])
def test_bars_off_the_declared_clock_are_refused(labels, timeframe, message):
    with pytest.raises(ValueError, match=message):
        _bound(_frame(labels), _premium_provider(), [("premium_1h", "close")], timeframe=timeframe, bar_label="end")


def test_clock_inherits_the_frame_offset_and_reads_calendared_labels_in_the_calendar_zone():
    from photontest.data_sources.datasets import frame_clock
    from photontest.engine.source_clock import source_bar_intervals

    frame = _frame(["2025-01-02"])
    frame.attrs["bar_offset_minutes"] = -40
    assert frame_clock(frame, {"bar_offset_minutes": None})["bar_offset_minutes"] == -40
    # NYSE start-labelled hourly bars stamped 09:30 New York wall time (naive): 14:30 UTC in January.
    starts, ends = source_bar_intervals(pd.DatetimeIndex(["2025-01-02 09:30", "2025-01-02 15:30"]), timeframe="1h",
                                        bar_label="start", calendar="NYSE")
    assert list(starts) == [pd.Timestamp("2025-01-02 14:30", tz="UTC"), pd.Timestamp("2025-01-02 20:30", tz="UTC")]
    assert ends[-1] == pd.Timestamp("2025-01-02 21:00", tz="UTC")  # the session's last bar ends at the close


def test_a_bound_frame_is_bound_once():
    from photontest.data_sources.datasets import bind_frame

    provider = _premium_provider()
    binding = resolve_binding([("premium_1h", "close")], provider)
    frame = _frame(pd.date_range("2025-01-01 08:00", periods=6, freq="h"))
    once = bind_frame(frame, binding, {"timeframe": "1h", "bar_label": "start"}, provider=provider)
    assert bind_frame(once, binding, {"timeframe": "1h", "bar_label": "start"}, provider=provider) is once
    assert once.attrs["dataset_columns"] == [PREMIUM]
    # Bound on start-labelled bars, the frame is not reused by a run that reads them as end-labelled.
    with pytest.raises(ValueError, match="bound to its datasets on the clock .*'start'.* reads its bars on .*'end'"):
        bind_frame(once, binding, {"timeframe": "1h"}, provider=provider)
    other = once.copy()
    other.attrs.pop("datasets")
    with pytest.raises(ValueError, match="already has column sv__premium_1h__close"):
        bind_frame(other, binding, {"timeframe": "1h"}, provider=provider)


def test_stale_record_is_missing_and_nothing_follows_the_last_bar():
    provider = FakeProvider([_row("premium_1h", "interval", "1h", "1h", ["close"])],
                            {"premium_1h": _records(["2025-01-01 10:00", "2025-01-01 13:00"], "AAA",
                                                    close=[1.0, 2.0])})
    frame = _frame(pd.date_range("2025-01-01 10:00", "2025-01-01 14:00", freq="h"))
    frame.loc[(pd.Timestamp("2025-01-01 14:00"), "AAA"), ["O", "H", "L", "C"]] = np.nan  # after the last real bar
    out = _bound(frame, provider, [("premium_1h", "close")], timeframe="1h", bar_label="end")
    values = out[PREMIUM].droplevel(1)
    assert values.loc["2025-01-01 10:00"] == 1.0
    assert values.loc["2025-01-01 11:00":"2025-01-01 12:00"].isna().all()  # older than max_age
    assert values.loc["2025-01-01 13:00"] == 2.0
    assert np.isnan(values.loc["2025-01-01 14:00"])


def test_binding_resolves_against_the_catalog_and_lists_the_valid_names():
    provider = _premium_provider()
    binding = resolve_binding([("PREMIUM_1H", "Close"), ("premium_1h", "close")], provider)
    assert binding.requests == (("premium_1h", "close"),) and binding.columns == (PREMIUM,)
    assert DatasetBinding.from_dict(binding.to_dict()) == binding and binding.prices is None
    with pytest.raises(ValueError, match="unknown dataset 'mark'; the catalog has premium_1h"):
        resolve_binding([("mark", "close")], provider)
    with pytest.raises(ValueError, match="has no field 'high'; its fields are open, close"):
        resolve_binding([("premium_1h", "high")], provider)


def test_default_provider_names_the_missing_flexdata_capability(monkeypatch):
    import types
    import sys

    monkeypatch.setattr(datasets, "_PROVIDER", None)
    monkeypatch.setitem(sys.modules, "photondata", types.SimpleNamespace(get=lambda *a, **k: None))
    with pytest.raises(ValueError, match=r"has no datasets\(\) and no get_dataset\(\)"):
        datasets.default_provider()
    # FlexData's client: fields as (field, raw column) pairs, an event row's cadence "settlement".
    events = _records(["2025-01-01 08:00"], "AAA", rate=[0.5], time_raw=["x"])
    client = FakeProvider([{"name": "funding", "time_kind": "event", "cadence": "settlement", "max_age": None,
                            "publish_delay": "0h", "fields": (("rate", "last_funding_rate"),
                                                              ("interval_hours", "funding_interval_hours"))}],
                          {"funding": events})
    monkeypatch.setitem(sys.modules, "photondata", types.SimpleNamespace(_db=lambda: client))
    assert datasets.default_provider() is client
    binding = resolve_binding([("funding", "rate")])
    out = bind_datasets(_frame(pd.date_range("2025-01-01 08:00", periods=2, freq="h")), binding,
                        {"timeframe": "1h", "bar_label": "end"})
    assert out[column_name("funding", "rate")].tolist()[1] == 0.5


# -- RTS scripts ---------------------------------------------------------------------------------------------------

SYMBOLS = ("AAAUSDT", "BBBUSDT")
TIMES = pd.date_range("2025-01-01 00:00", periods=160, freq="h")


def _bars_csv(folder: Path) -> None:
    rng = np.random.default_rng(3)
    rows = []
    for symbol in SYMBOLS:
        close = 100 + np.cumsum(rng.normal(0, 1, len(TIMES)))
        open_ = np.r_[close[0], close[:-1]]
        for t, o, c in zip(TIMES, open_, close):
            rows.append([t.strftime("%Y-%m-%d"), t.strftime("%H:%M"), symbol, o, max(o, c) + 0.5,
                         min(o, c) - 0.5, c, 1000])
    pd.DataFrame(rows).to_csv(folder / "bars.csv", index=False, header=False)


def _rts_premium(extra=None):
    rng = np.random.default_rng(11)
    ends = TIMES + pd.Timedelta(hours=1)  # start-labelled bars: the bar at t ends t + 1h
    frames = [_records(ends, symbol, close=rng.normal(0, 1, len(ends)), open=rng.normal(0, 1, len(ends)))
              for symbol in SYMBOLS]
    if extra is not None:
        frames.append(extra)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def provider(monkeypatch):
    fake = FakeProvider([_row("premium_1h", "interval", "1h", "1h", ["open", "close"]),
                         _row("mark_1h", "interval", "1h", "1h", ["close"])],
                        {"premium_1h": _rts_premium(), "mark_1h": _rts_premium()})
    monkeypatch.setattr(datasets, "_PROVIDER", fake)
    return fake


HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start

Settings:
    StartDate: Earliest
    EndDate: Latest
    BarSize: Hourly
"""

SCRIPT = HEAD + """
Parameters:
    Cut: 0.5

Data:
    Prem: StoreValue(premium_1h, close)

Strategy: Premium
    Side: Long
    EntrySetup: Prem > Cut and StoreValue(premium_1h, close)[1] < Cut
    ExitRule: BarsHeld >= 3 or Prem < -1
    QtyType: Percent
    Quantity: 40
"""


def _script(folder: Path, text: str, name: str = "s.rts") -> Path:
    if not (folder / "bars.csv").exists():
        _bars_csv(folder)
    path = folder / name
    path.write_text(text)
    return path


def _trades(result):
    rows = [r for r in result.results if r.get("strategy_name") != "PORTFOLIO"][0]["trades"]
    return [(t["symbol"], int(t["entry_date"]), int(t["exit_date"]), round(float(t["entry_price"]), 6),
             round(float(t["exit_price"]), 6), round(float(t["shares"]), 4)) for t in rows]


def _signal_trades(folder: Path, frame_column: pd.Series) -> list:
    """The expected entries: the same rule on the bound column, computed by hand on the frame."""
    out = []
    for symbol in SYMBOLS:
        values = frame_column.xs(symbol, level=1).to_numpy()
        out.extend((symbol, i) for i in range(1, len(values)) if values[i] > 0.5 and values[i - 1] < 0.5)
    return out


def test_check_accepts_store_value_and_lists_the_addition(tmp_path, provider):
    from photontest.rts_check import check_rts_with_additions

    path = _script(tmp_path, SCRIPT)
    diagnostics, used, _ = check_rts_with_additions(path)
    assert not [d for d in diagnostics if d.severity == "error"], diagnostics
    assert "StoreValue" in [row.name for row, _ in used]
    diagnostics, _, _ = check_rts_with_additions(path, realtest=True)
    assert any("StoreValue is a PhotonTest addition" in d.message for d in diagnostics)


@pytest.mark.parametrize("text,message", [
    ("StoreValue(mark, close)", "unknown dataset 'mark'; the catalog has mark_1h, premium_1h"),
    ("StoreValue(premium_1h, high)", "has no field 'high'; its fields are open, close"),
    ("StoreValue(premium_1h)", "StoreValue takes a dataset name and a field name"),
])
def test_unknown_dataset_or_field_is_refused_at_check_and_import(tmp_path, provider, text, message):
    from photontest.realtest_execution import run_rts
    from photontest.rts_check import check_rts

    path = _script(tmp_path, SCRIPT.replace("StoreValue(premium_1h, close)[1]", text + "[1]"))
    assert any(message in d.message for d in check_rts(path) if d.severity == "error")
    with pytest.raises(ValueError, match=message.split(";")[0].replace("(", r"\(").replace(")", r"\)")):
        run_rts(path, engine_options={"core": "rust_only"})


def test_vertical_slice_test_on_both_cores(tmp_path, provider):
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.realtest_execution import _rts_data_spec, run_rts
    from photontest.rts_import import import_rts

    path = _script(tmp_path, SCRIPT)
    results = {core: run_rts(path, engine_options={"core": core}) for core in CORES}
    assert results["rust_only"].core_path == "rust" and results["python"].core_path == "python"
    assert _trades(results["python"]) == _trades(results["rust_only"])
    final = {core: float(np.asarray(result.results[0]["equity_curve"], dtype=float)[-1])
             for core, result in results.items()}
    assert final["python"] == pytest.approx(final["rust_only"], rel=1e-9)
    assert results["rust_only"].data_used["datasets"]["requests"] == [["premium_1h", "close"]]
    # The entries are exactly the rule on the bound column (a decision at bar t reads the row ending at t's close).
    config, _ = import_rts(path)
    frame = load_data(_rts_data_spec(config, None))  # the one binding point
    assert frame.attrs["datasets"] == config["datasets"] and config["engine_options"]["dataset_columns"] == [PREMIUM]
    dates = pd.DatetimeIndex(sorted(frame.index.get_level_values(0).unique()))
    expected = _signal_trades(tmp_path, frame[PREMIUM])
    entries = {(symbol, entry) for symbol, entry, *_ in _trades(results["rust_only"])}
    assert entries and entries <= {(symbol, i + 1) for symbol, i in expected}  # NextOpen after the signal bar
    assert len(dates) == len(TIMES)


def test_future_record_changes_no_earlier_decision(tmp_path, monkeypatch):
    from photontest.realtest_execution import run_rts

    cut = TIMES[100] + pd.Timedelta(hours=1)  # first readable at the close of bar 100
    huge = pd.concat([_records([cut], symbol, close=[1e9], open=[0.0]) for symbol in SYMBOLS])
    base = _rts_premium()
    changed = pd.concat([base[base["available_at"] != cut], huge], ignore_index=True)
    path = _script(tmp_path, SCRIPT)
    rows = [_row("premium_1h", "interval", "1h", "1h", ["open", "close"])]
    for core in CORES:
        entries = {}
        for label, frame in (("base", base), ("changed", changed)):
            monkeypatch.setattr(datasets, "_PROVIDER", FakeProvider(rows, {"premium_1h": frame}))
            # Each entry on its own (symbol, bar, price, shares): whether or when it later exits does not matter.
            entries[label] = sorted((symbol, entry, price, shares) for symbol, entry, _, price, _, shares
                                    in _trades(run_rts(path, engine_options={"core": core})) if entry <= 100)
        assert entries["base"] and entries["base"] == entries["changed"], core


def test_optimize_and_sweep_read_the_binding(tmp_path, provider):
    from photontest.realtest_execution import run_rts
    from photontest.rts_variants import list_numbers, sweep_script

    path = _script(tmp_path, SCRIPT.replace("    Cut: 0.5", "    Cut: 0.3, 0.7 def 0.5 {x}"))
    optimized = {core: run_rts(path, mode="optimize", engine_options={"core": core}) for core in CORES}
    for core, result in optimized.items():
        assert len(result.optimization.trials) == 3, core
        assert result.data_used["datasets"]["requests"] == [["premium_1h", "close"]], core
    trades = {core: dict(zip(result.tables["testlist"]["Cut"], result.tables["testlist"]["Trades"]))
              for core, result in optimized.items()}
    assert trades["python"] == trades["rust_only"] and len(set(trades["python"].values())) > 1  # Cut matters
    for cut, count in trades["rust_only"].items():
        single = _script(tmp_path, SCRIPT.replace("    Cut: 0.5", f"    Cut: {cut}"), f"cut{cut}.rts")
        assert len(_trades(run_rts(single, engine_options={"core": "rust_only"}))) == count
    path = _script(tmp_path, SCRIPT, "sweep.rts")
    name = next(n["name"] for n in list_numbers(path) if ".quantity@" in n["name"])
    sweep = sweep_script(path, [name], mode="list", values=[20, 40], engine_options={"core": "rust_only"},
                         registry_path=tmp_path / "trials.sqlite")
    rows = sweep["variants"]
    assert [row["status"] for row in rows] == ["completed", "completed"], rows
    single = run_rts(path, engine_options={"core": "rust_only"})
    assert rows[1]["metrics"]["Trades"] == len(_trades(single))
    assert rows[0]["data_used"]["datasets"]["requests"] == [["premium_1h", "close"]]


def test_scripts_with_different_bindings_never_share_sweep_data(tmp_path, provider):
    from photontest.rts_variants import _shared_sweep_data

    a = _script(tmp_path, SCRIPT, "a.rts")
    b = _script(tmp_path, SCRIPT.replace("StoreValue(premium_1h, close)[1]", "StoreValue(mark_1h, close)[1]"),
                "b.rts")
    job = lambda path: {"path": str(path), "execution_text": path.read_text(), "engine_options": None}  # noqa: E731
    assert _shared_sweep_data([job(a), job(b)]) is None
    shared = _shared_sweep_data([job(a), job(a)])
    assert PREMIUM in shared.columns and column_name("mark_1h", "close") not in shared.columns


def test_daily_strategy_on_hourly_bars_passes_check(tmp_path, provider):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("Strategy: Premium\n", "Strategy: Premium\n    BarSize: Daily\n")
    errors = [d.message for d in check_rts(_script(tmp_path, text)) if d.severity == "error"]
    assert not [m for m in errors if "StoreValue" in m], errors


@pytest.mark.parametrize("formula,refused", [("Daily(StoreValue(premium_1h, close), 1) > 0", False),
                                             ("Extern(~Daily, Prem > 0)", False),
                                             ("Daily(StoreValue(premium_1h, close), 0) > 0", True),
                                             ("TF(h4, Prem, 0) > 0", True)])
def test_coarse_reads_check_and_forming_reads_are_refused(tmp_path, provider, formula, refused):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("EntrySetup: Prem > Cut and", f"EntrySetup: {formula} and")
    errors = [d.message for d in check_rts(_script(tmp_path, text)) if d.severity == "error"]
    forming = [m for m in errors if "reads StoreValue on the forming" in m and "no read cutoff yet" in m]
    assert bool(forming) == refused, errors


def test_test_clock_selector_is_accepted_and_scan_reads_are_checked(tmp_path, provider):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("EntrySetup: Prem > Cut and", "EntrySetup: Extern(~Hourly, Prem > Cut) and Hourly(Prem, 0) > 0 and")
    errors = [d.message for d in check_rts(_script(tmp_path, text)) if d.severity == "error"]
    assert not [m for m in errors if "StoreValue" in m], errors
    scan = HEAD + """
Data:
    Prem: StoreValue(premium_1h, close)

Scan:
    Daily: Daily(Prem, 0)
    Filter: Prem > 0

Strategy: P
    Side: Long
    EntrySetup: C > O
"""
    errors = [d.message for d in check_rts(_script(tmp_path, scan, "scan.rts"), mode="scan") if d.severity == "error"]
    assert any("reads StoreValue on the forming daily period" in m for m in errors), errors


def test_funding_alias_reading_store_value_is_refused(tmp_path, provider):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("    BarSize: Hourly\n\nParameters", "    BarSize: Hourly\n    Funding: F\n\nParameters").replace(
        "    Prem: StoreValue(premium_1h, close)\n", "    Prem: StoreValue(premium_1h, close)\n    F: Prem * C\n")
    errors = [d.message for d in check_rts(_script(tmp_path, text)) if d.severity == "error"]
    assert any("StoreValue through a Data or Library item reads the signal cutoff" in m for m in errors), errors


def test_funding_formula_reading_an_interval_dataset_is_refused(tmp_path, provider):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("    BarSize: Hourly\n\nParameters", "    BarSize: Hourly\n    Funding: StoreValue(premium_1h, close)\n\nParameters")
    errors = [d.message for d in check_rts(_script(tmp_path, text)) if d.severity == "error"]
    assert any("Funding charges settlements, so it reads only an event dataset" in m for m in errors), errors


def test_load_flexdata_binds_with_the_same_rule(monkeypatch, provider):
    photondata = pytest.importorskip("photondata")

    import photontest.data_sources.flexdata_capability as capability
    from photontest.data import load_flexdata

    bars = _frame(TIMES[:5], symbols=SYMBOLS).rename(columns={"O": "open", "H": "high", "L": "low", "C": "close",
                                                               "V": "volume"})
    monkeypatch.setattr(capability, "require_flexdata_capability", lambda: None)
    monkeypatch.setattr(photondata, "get", lambda *args, **kwargs: bars.copy(), raising=False)
    out = load_flexdata(list(SYMBOLS), timeframe="1h", market="crypto", datasets=[("premium_1h", "close")])
    expected = bind_datasets(out.drop(columns=[PREMIUM]), resolve_binding([("premium_1h", "close")], provider),
                             {"timeframe": "1h", "bar_label": "start"}, provider)
    assert out[PREMIUM].equals(expected[PREMIUM]) and out[PREMIUM].notna().all()
    with pytest.raises(ValueError, match="needs the bars' label"):
        load_flexdata(["SPY"], timeframe="1h", market="stocks", datasets=[("premium_1h", "close")])


def test_runs_reading_store_value_are_never_reused(tmp_path, provider):
    from photontest.rts_variants import reusable_data_used

    assert reusable_data_used(_script(tmp_path, SCRIPT)) is None
    assert reusable_data_used(_script(tmp_path, HEAD + "\nStrategy: P\n    Side: Long\n    EntrySetup: C > O\n"
                                      "    ExitRule: BarsHeld >= 2\n", "plain.rts")) is not None


def test_managed_portfolio_load_binds_once(tmp_path, provider):
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.realtest_execution import _rts_data_spec
    from photontest.rts_import import import_rts

    config, _ = import_rts(_script(tmp_path, SCRIPT))
    rts_frame = load_data(_rts_data_spec(config, None))
    # A PhotonDesk managed run: the PortfolioConfig at the adapter's load point, no RTS wrapper.
    spec = RunSpec(portfolio_name=config["name"], data_source=config["data_source"], start_date="1900-01-01",
                   end_date="2100-01-01", initial_capital=100_000, engine_options=dict(config["engine_options"]))
    managed = load_data(spec, portfolio_config=PortfolioConfig.from_dict(config))
    assert managed[PREMIUM].equals(rts_frame[PREMIUM]) and managed[PREMIUM].notna().any()
    assert len(provider.calls) == 2  # one fetch per load, none from a second binding


def test_default_flexdata_crypto_route_reads_binance_start_labels(monkeypatch, provider):
    import json

    photondata = pytest.importorskip("photondata")

    import photontest.data_sources.flexdata_capability as capability
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.models import RunSpec

    bars = _frame(TIMES[:6], symbols=SYMBOLS).rename(columns={"O": "open", "H": "high", "L": "low", "C": "close",
                                                               "V": "volume"})
    monkeypatch.setattr(capability, "require_flexdata_capability", lambda: None)
    monkeypatch.setattr(photondata, "get", lambda *args, **kwargs: bars.copy(), raising=False)
    binding = resolve_binding([("premium_1h", "close")], provider)
    config = {"datasets": binding.to_dict(), "engine_options": {}}
    options = {"flexdata_market": "crypto", "flexdata_timeframe": "1h", "timeframe": "1h",
               "use_portfolio_config": True, "portfolio_config_json": json.dumps(config),
               # The same requests through flexdata_kwargs: the loader binds, the adapter keeps that binding.
               "flexdata_kwargs": {"datasets": [("premium_1h", "close")]}}
    out = load_data(RunSpec(portfolio_name="x", data_source="flexdata:" + ",".join(SYMBOLS), start_date="2025-01-01",
                            end_date="2025-01-02", initial_capital=1.0, engine_options=options))
    # The bar opening at 00:00 closes 01:00 and reads the record ending 01:00 (not the one ending 02:00).
    premium = _rts_premium()
    expected = premium[(premium["symbol"] == SYMBOLS[0]) & (premium["time_end"] == TIMES[1])]["close"].iloc[0]
    assert out[PREMIUM].xs(SYMBOLS[0], level=1).iloc[0] == expected
    assert len(provider.calls) == 1


ROUTE = HEAD + """
Data:
    BarSize: Hourly
    Prem: StoreValue(premium_1h, close)
    Step: 0.05 + 0.5 * (Prem > 0)

Strategy: P
    Side: Long
    EntrySetup: C > O
    ExitRule: BarsHeld >= 2
"""


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("extra,options,message", [
    ("    QtyType: Shares\n    Quantity: 10 + Abs(Prem)\n", {"entry_quantity_expr_timing": "fill_bar"},
     "high, low, close or volume|H/L/C/V"),
    ("    Slippage: Abs(Prem) * 0.01\n", {}, "(?i)slippage"),
    ("    ExitStop: L - 1\n    StopSlip: Abs(Prem) * 0.01\n", {}, "stop_slip is read on the fill bar and reads StoreValue"),
    ("    ExitLimit: H + 100\n    LimitSlip: Abs(Prem) * 0.01\n", {}, "limit_slip is read on the fill bar and reads StoreValue"),
])
def test_fill_time_reads_through_a_data_clock_alias_are_refused(tmp_path, provider, core, extra, options, message):
    from photontest.realtest_execution import run_rts

    if core == "rust_only" and "Slip:" in extra and "    Slippage" not in extra:
        pytest.skip("the Rust core refuses every route slippage that reads market data, so no timing rule is seen")
    # Data BarSize: Hourly turns the aliases into generated clock matrices; the checks read the authored formula.
    with pytest.raises(Exception, match=message):
        run_rts(_script(tmp_path, ROUTE + extra), engine_options={"core": core, **options})
    # The control: the same formula on the previous bar runs, so the refusal is the StoreValue timing rule.
    lagged = _script(tmp_path, ROUTE + extra.replace("Abs(Prem)", "Abs(Prem[1])"), "lagged.rts")
    assert _trades(run_rts(lagged, engine_options={"core": core, **options}))


@pytest.mark.parametrize("core", CORES)
def test_price_round_through_a_data_clock_alias_uses_the_previous_step(tmp_path, provider, core):
    from photontest.realtest_execution import run_rts

    def trades(extra, name):
        return _trades(run_rts(_script(tmp_path, ROUTE + extra, name), engine_options={"core": core}))

    rounded, by_hand, plain = trades("    PriceRound: Step\n", "a.rts"), trades("    PriceRound: Step[1]\n", "b.rts"), \
        trades("", "c.rts")
    assert rounded and rounded == by_hand and rounded != plain


@pytest.mark.parametrize("core", CORES)
def test_a_custom_column_named_like_a_dataset_is_not_close_only(core):
    frame = _panel()
    frame.attrs.pop("dataset_columns")
    frame = frame.rename(columns={PREMIUM: "sv__legacy"})
    strategy = _strategy(entry_setup="C > O", slippage="Abs(sv__legacy) * 0.01")
    assert _run(strategy, frame, core)["trades"]  # no binding: an ordinary column, as before StoreValue
    with pytest.raises(Exception, match="(?i)slippage|H/L/C/V"):
        _run(strategy, frame, core, dataset_columns=["sv__legacy"])


@pytest.mark.parametrize("core", CORES)
def test_a_shared_cache_keeps_the_close_only_columns(core):
    from photontest.shared_cache import SharedDataCache

    cache = SharedDataCache.from_df(_panel())
    assert cache.build_metadata["dataset_columns"] == [PREMIUM]
    with pytest.raises(Exception, match="high, low, close or volume|H/L/C/V"):
        _run(_strategy(quantity_expr=f"10 + {PREMIUM}"), cache, core, entry_quantity_expr_timing="fill_bar")


def test_route_slippage_on_prices_runs_as_before():
    # OpenSlip: C * 0.01 (the native formula_context case) is no StoreValue read, with or without a binding.
    result = _run(_strategy(entry_setup="C > O", open_slip="C * 0.01"), _panel(), "python")
    assert result["trades"]


def test_calendared_intraday_bars_with_gaps_bind():
    frame = _frame(pd.DatetimeIndex(["2025-01-02 09:30", "2025-01-02 15:30", "2025-01-03 09:30"]))
    provider = FakeProvider([_row("premium_1h", "interval", "1h", "2h", ["close"])],
                            {"premium_1h": _records(["2025-01-02 15:00"], "AAA", close=[3.0])})
    out = _bound(frame, provider, [("premium_1h", "close")], timeframe="1h", bar_label="start", calendar="NYSE")
    assert out[PREMIUM].iloc[0] == 3.0  # the 09:30 bar closes 15:30 UTC and reads the record ending 15:00


def test_event_on_a_row_without_a_real_bar_is_read_by_no_bar():
    labels = pd.date_range("2025-01-01 06:00", "2025-01-01 10:00", freq="h")
    frame = _frame(labels)
    frame.loc[(pd.Timestamp("2025-01-01 08:00"), "AAA"), ["O", "H", "L", "C"]] = np.nan  # no real bar 07:00-08:00
    out = _bound(frame, _funding(["2025-01-01 06:30", "2025-01-01 07:30", "2025-01-01 09:30"]),
                 [("funding", "rate")], timeframe="1h", bar_label="end")
    values = out[column_name("funding", "rate")].droplevel(1)
    assert values.loc["2025-01-01 07:00"] == 1.0 and np.isnan(values.loc["2025-01-01 08:00"])
    assert values.loc["2025-01-01 09:00"] == 0.0 and values.loc["2025-01-01 10:00"] == 3.0


def test_a_frame_bound_earlier_still_meets_the_test_clock():
    from photontest.data_sources.datasets import bind_frame

    provider = _premium_provider()
    binding = resolve_binding([("premium_1h", "close")], provider)
    frame = _frame(pd.date_range("2025-01-01 08:00", periods=6, freq="h"))
    frame.attrs["timeframe"] = "1h"
    once = bind_frame(frame, binding, {"bar_label": "start"}, provider=provider)
    with pytest.raises(ValueError, match="the data's bars are 1h and the test clock is 1d"):
        bind_frame(once, binding, {"timeframe": "1d"}, provider=provider)


def test_scan_column_alias_read_on_a_forming_period_is_refused(tmp_path, provider):
    from photontest.rts_check import check_rts

    scan = HEAD + """
Scan:
    Prem: StoreValue(premium_1h, close)
    Daily: Daily(Prem, 0)

Strategy: P
    Side: Long
    EntrySetup: C > O
"""
    errors = [d.message for d in check_rts(_script(tmp_path, scan, "scan.rts"), mode="scan") if d.severity == "error"]
    assert any("reads StoreValue on the forming daily period" in m for m in errors), errors


def test_a_clock_without_a_bar_label_names_the_declaration():
    from photontest.engine.source_clock import resolve_source_clock_metadata

    frame = _frame(pd.date_range("2025-01-01", periods=48, freq="h"))
    frame.attrs["timeframe"] = "1h"
    with pytest.raises(ValueError, match=r"declare Import BarTimes .*bar_label option"):
        resolve_source_clock_metadata(frame, options={"timeframe": "1h"},
                                      strategies=[_strategy(decision_timeframe="1d")])


# -- availability inside a bar (Python API, both cores) ---------------------------------------------------------------


def _panel(missing=None):
    """Two hourly symbols with a bound premium column."""
    rng = np.random.default_rng(5)
    frames = []
    for symbol in SYMBOLS:
        close = 100 + np.cumsum(rng.normal(0, 1, 120))
        open_ = np.r_[close[0], close[:-1]]
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + 0.5,
                                    "L": np.minimum(open_, close) - 0.5, "C": close, "V": 1000.0,
                                    PREMIUM: rng.normal(0, 1, 120)},
                                   index=pd.MultiIndex.from_product([TIMES[:120], [symbol]],
                                                                    names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    if missing is not None:
        frame = frame.drop(index=missing)
    # As bind_datasets stamps a bound frame: the run treats exactly these columns as known at the close.
    frame.attrs.update(timeframe="1h", bar_label="start", dataset_columns=[PREMIUM])
    return frame


def _run(strategy, frame, core, **options):
    import photontest as pt

    return pt.run_backtest_advanced_fast(strategy, frame, initial_capital=100_000,
                                         options={"core": core, "timeframe": "1h", **options})


def _strategy(**fields):
    import photontest as pt

    base = dict(name="S", side="long", entry_setup=f"{PREMIUM} > 0.8", exit_rule="bars_held >= 3",
                max_positions=2, qty_type="shares", quantity=10, entry_time="next_open")
    return pt.AdvancedStrategy(**{**base, **fields})


def _result_trades(result):
    return [(t["symbol"], int(t["entry_date"]), int(t["exit_date"]), round(float(t["entry_price"]), 6),
             round(float(t["exit_price"]), 6), round(float(t["shares"]), 4)) for t in result["trades"]]


@pytest.mark.parametrize("core", CORES)
def test_fill_bar_quantity_reading_store_value_is_refused_and_runs_with_a_lag(core):
    frame = _panel()
    with pytest.raises(Exception, match="high, low, close or volume|H/L/C/V"):
        _run(_strategy(quantity_expr=f"10 + {PREMIUM}"), frame, core, entry_quantity_expr_timing="fill_bar")
    result = _run(_strategy(quantity_expr=f"10 + Abs({PREMIUM}[1])"), frame, core,
                  entry_quantity_expr_timing="fill_bar")
    assert result["trades"]


@pytest.mark.parametrize("core", CORES)
def test_open_slippage_reading_store_value_is_refused(core):
    with pytest.raises(Exception, match="(?i)slippage"):
        _run(_strategy(slippage=f"Abs({PREMIUM}) * 0.01"), _panel(), core)


@pytest.mark.parametrize("core", CORES)
def test_price_round_reading_store_value_uses_the_previous_observed_step(core):
    missing = [(TIMES[40], "AAAUSDT")]
    frame = _panel(missing)
    frame[PREMIUM] = 0.05 + 0.5 * (frame[PREMIUM] > 0)  # a positive step
    # The rule by hand: each row takes the symbol's previous observed bar's step (NaN on its first bar).
    previous = frame[PREMIUM].groupby(level=1).shift(1)
    frame["step_by_hand"] = previous
    order = dict(entry_setup="C > O")
    rounded = _run(_strategy(price_round=PREMIUM, **order), frame, core)
    by_hand = _run(_strategy(price_round="step_by_hand", **order), frame, core)
    plain = _run(_strategy(**order), frame, core)
    assert _result_trades(rounded) == _result_trades(by_hand) and rounded["trades"]
    assert _result_trades(rounded) != _result_trades(plain)  # the step does round the fills


@pytest.mark.parametrize("core", CORES)
def test_exit_stop_from_store_value_first_fills_the_next_bar(core):
    frame = _panel()
    stop_bar = 30
    level = np.where(np.arange(120) >= stop_bar, 1e6, 0.0)  # far above the price from bar 30: fills at once
    frame[PREMIUM] = np.tile(level, 2).reshape(2, 120).T.reshape(-1)
    strategy = _strategy(entry_setup="BarNum = 5", exit_rule="0", exit_stop=PREMIUM, max_positions=2)
    trades = _result_trades(_run(strategy, frame, core))
    assert {exit for _, _, exit, *_ in trades} == {stop_bar + 1}, trades
