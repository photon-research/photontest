"""Parquet pushdown must preserve the full-read managed data contract exactly."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.domain.models import RunSpec
from photontest.data import bind_realtest_stock_data, normalize_ohlcv_columns


def _legacy_load(spec):
    """The original parquet path, including its pre-mask metadata and index levels."""
    raw = pd.read_parquet(spec.data_source)
    if isinstance(raw.index, pd.MultiIndex):
        frame = raw
    else:
        raw["date"] = pd.to_datetime(raw["date"])
        frame = raw.set_index(["date", "symbol"]).sort_index()
    frame = normalize_ohlcv_columns(frame)
    options = spec.engine_options
    frame = bind_realtest_stock_data(frame, {"engine_options": options,
                                           "realtest_source": options.get("realtest_source", {})})
    if options.get("_risk_free_rate_symbol"):
        from photontest.engine.driver_accounting import bind_risk_free_rate_symbol
        frame, _ = bind_risk_free_rate_symbol(frame, options["_risk_free_rate_symbol"], options=options)
    frame.attrs.setdefault("source_symbols", list(map(str, frame.index.get_level_values("symbol").unique())))
    dates = pd.to_datetime(frame.index.get_level_values("date"), utc=True)
    start, end = pd.to_datetime(spec.start_date, utc=True), pd.to_datetime(spec.end_date, utc=True)
    mask = ((dates >= start) & (dates < end + pd.Timedelta(days=1))
            if adapter._is_date_only_string(spec.end_date) else (dates >= start) & (dates <= end))
    return frame.loc[mask]


def _write_panel(path, timezone=None, *, indexed=False, attrs=None):
    dates = pd.to_datetime(["2024-12-01", "2025-01-01", "2025-01-02 00:00:00",
                            "2025-01-02 23:59:59.999999999", "2025-01-03", "2025-02-01"],
                           format="mixed")
    if timezone:
        dates = dates.tz_localize(timezone)
    records = [(date, symbol) for date in dates for symbol in ["ZZZ", "AAA", "BBB"]]
    records += [(dates[0], "BEFORE"), (dates[-1], "AFTER"), (pd.NaT, "NAT_ONLY")]
    frame = pd.DataFrame(records, columns=["date", "symbol"])
    for i, column in enumerate(["open", "high", "low", "close", "volume"]):
        frame[column] = (np.arange(len(frame)) + i / 10).astype("float32" if i == 0 else "float64")
    frame = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    if indexed:
        frame = frame.set_index(["date", "symbol"])
    frame.attrs.update(attrs or {})
    frame.to_parquet(path, row_group_size=4, index=indexed)


def _assert_exact(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.attrs == expected.attrs
    for left, right in zip(actual.index.levels, expected.index.levels):
        pd.testing.assert_index_equal(left, right, exact=True)


@pytest.mark.parametrize("timezone", [None, "America/New_York", "Asia/Tokyo"])
@pytest.mark.parametrize("end", ["2025-01-02", "2025-01-02 12:00:00+00:00"])
def test_parquet_window_matches_full_read(tmp_path, monkeypatch, timezone, end):
    path = tmp_path / "panel.parquet"
    _write_panel(path, timezone, attrs={"custom": {"meaning": "preserved"}})
    spec = RunSpec("window", str(path), "2025-01-01", end)
    expected = _legacy_load(spec)
    reads = []
    original_read = pd.read_parquet

    def read(*args, **kwargs):
        frame = original_read(*args, **kwargs)
        reads.append((kwargs, len(frame)))
        return frame

    monkeypatch.setattr(pd, "read_parquet", read)
    actual = adapter.load_data(spec)
    _assert_exact(actual, expected)
    assert "BEFORE" in actual.attrs["source_symbols"]
    assert "AFTER" in actual.attrs["source_symbols"]
    identity = adapter.build_loaded_data_provenance(spec, actual)
    legacy_identity = adapter.build_loaded_data_provenance(spec, expected)
    legacy_identity["symbols"] = sorted({str(v) for v in expected.index.get_level_values("symbol")})
    assert identity == legacy_identity
    filtered_reads = [(kwargs, rows) for kwargs, rows in reads if kwargs.get("filters") is not None]
    assert filtered_reads, "bounded parquet runs must push down a date filter"
    assert all(rows < pq.ParquetFile(path).metadata.num_rows for _, rows in filtered_reads)


@pytest.mark.parametrize("options,attrs,indexed", [
    ({"_risk_free_rate_symbol": "AAA"}, {}, False),
    ({}, {"futures_roll_provenance": {"source": "supplied"}}, False),
    ({"use_portfolio_config": True, "portfolio_config_json": json.dumps({"strategies": [{"roll_cost": "1"}]})}, {}, False),
    ({"realtest_data_bindings": {"metadata": []}}, {}, False),
    ({}, {}, True),
])
def test_history_consumers_and_stored_index_keep_full_read(tmp_path, monkeypatch, options, attrs, indexed):
    path = tmp_path / "history.parquet"
    _write_panel(path, indexed=indexed, attrs=attrs)
    spec = RunSpec("history", str(path), "2025-01-01", "2025-01-02", engine_options=options)
    reads = []
    original_read = pd.read_parquet

    def read(*args, **kwargs):
        reads.append(kwargs)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read)
    # Roll-cost validation has its own tests; inspect the read before that consumer runs.
    if attrs or "portfolio_config_json" in options:
        import photontest.futures_identity as futures
        monkeypatch.setattr(futures, "preserve_roll_costs_on_frame_filter", lambda *args, **kwargs: None)
    actual = adapter.load_data(spec)
    assert reads and all(not kwargs.get("filters") for kwargs in reads)
    if options.get("_risk_free_rate_symbol") or indexed:
        _assert_exact(actual, _legacy_load(spec))


@pytest.mark.parametrize("include,exclude", [(["aaa", "bbb", "extra"], []), ([], ["absent"])])
def test_filter_symbols_all_present_returns_same_frame(include, exclude):
    frame = pd.DataFrame({"C": [1.0, 2.0]}, index=pd.MultiIndex.from_product(
        [pd.to_datetime(["2025-01-01"]), ["AAA", "BBB"]], names=["date", "symbol"]))
    frame.attrs["custom"] = {"list": [1, 2]}
    actual = adapter._filter_symbols(frame, include, exclude)
    _assert_exact(actual, frame)
    assert actual is frame


def test_filter_symbols_still_removes_subset_and_rejects_empty():
    frame = pd.DataFrame({"C": [1.0, 2.0]}, index=pd.MultiIndex.from_product(
        [pd.to_datetime(["2025-01-01"]), ["AAA", "BBB"]], names=["date", "symbol"]))
    pd.testing.assert_frame_equal(adapter._filter_symbols(frame, ["aaa"]), frame.iloc[:1], check_exact=True)
    with pytest.raises(ValueError, match="removed all symbols"):
        adapter._filter_symbols(frame, ["absent"])


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_full_source_levels_and_membership(tmp_path, unit, categorical, empty):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2025-01-02", "2025-01-01", None]).as_unit(unit),
        "symbol": ["B", "A", "B", None], "C": [1., 2., 3., 4.],
    })
    if categorical:
        frame["symbol"] = pd.Categorical(frame["symbol"], categories=["Z", "B", "A"], ordered=True)
    path = tmp_path / "levels.parquet"
    frame.to_parquet(path, index=False)
    spec = RunSpec("levels", str(path), "2030-01-01" if empty else "2025-01-01",
                   "2030-01-02" if empty else "2025-01-02 12:00:00.000000001")
    _assert_exact(adapter.load_data(spec), _legacy_load(spec))


def test_explicit_source_membership_attr_is_preserved(tmp_path):
    path = tmp_path / "attrs.parquet"
    _write_panel(path, attrs={"source_symbols": ["AUTHORED", "MEMBERSHIP"]})
    spec = RunSpec("attrs", str(path), "2025-01-01", "2025-01-02")
    _assert_exact(adapter.load_data(spec), _legacy_load(spec))


@pytest.mark.parametrize("recipe,pushed", [
    ({"DataSource": "CSV", "CSVFile": "prices.csv"}, True),
    ({"DataSource": "CSV", "CSVFile": "prices.csv", "SymInfoFile": "info.csv"}, False),
    ({"DataSource": "CSV", "CSVFile": "prices.csv", "EventListFile": "events.csv"}, False),
])
def test_price_only_import_recipe_takes_the_window_pushdown(tmp_path, monkeypatch, recipe, pushed):
    """A price-only Import recipe reads nothing outside the window; stock files keep the full read."""
    import photontest.data as data_module

    path = tmp_path / "recipe.parquet"
    _write_panel(path)
    options = {"realtest_source": {"import_sources": [recipe]}}
    spec = RunSpec("recipe", str(path), "2025-01-01", "2025-01-02", engine_options=options)
    monkeypatch.setattr(data_module, "bind_realtest_stock_data", lambda panel, config: panel)
    expected = _legacy_load(spec) if pushed else None  # stock files are not on disk here
    reads = []
    original_read = pd.read_parquet

    def read(*args, **kwargs):
        reads.append(kwargs)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read)
    actual = adapter.load_data(spec)
    if pushed:
        _assert_exact(actual, expected)
    assert any(kwargs.get("filters") for kwargs in reads) == pushed



def test_level_unique_matches_level_values_unique():
    from photontest.app_services.adapters.photontest_adapter import _level_unique

    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-03"]), ["B", "A", "A", "C"]],
        names=["date", "symbol"],
    )
    sliced = index[[0, 2]]  # levels keep the unused "C" and dates
    for idx in (index, sliced):
        for name in ("date", "symbol"):
            assert _level_unique(idx, name).equals(idx.get_level_values(name).unique())
    with_missing = pd.MultiIndex.from_arrays([[1, 2, 3], ["A", None, "A"]], names=["date", "symbol"])
    assert list(_level_unique(with_missing, "symbol")) == list(with_missing.get_level_values("symbol").unique())


def _write_plain_panel(path, *, attrs=None):
    """Naive ns dates without nulls, shuffled rows, a duplicate key, float32 and int columns."""
    dates = pd.to_datetime(["2024-12-01", "2025-01-01", "2025-01-02 00:00:00", "2025-01-02 23:00:00",
                            "2025-01-03", "2025-02-01"], format="mixed")
    records = [(date, symbol) for date in dates for symbol in ["ZZZ", "AAA", "BBB"]]
    records += [(dates[0], "BEFORE"), (dates[-1], "AFTER"), records[4]]
    frame = pd.DataFrame(records, columns=["date", "symbol"])
    frame["open"] = np.arange(len(frame), dtype="float32")
    for column in ["high", "low", "close"]:
        frame[column] = np.arange(len(frame)) + 0.5
    frame.loc[2, "close"] = np.nan
    frame["volume"] = np.arange(len(frame), dtype="int64")
    frame = frame.sample(frac=1, random_state=7).reset_index(drop=True)
    frame.attrs.update(attrs or {})
    frame.to_parquet(path, row_group_size=4, index=False)


@pytest.mark.parametrize("start,end", [("2025-01-01", "2025-01-02"), ("2024-11-01", "2025-03-01"),
                                       ("2030-01-01", "2030-01-02")])
def test_arrow_panel_matches_general_path(tmp_path, monkeypatch, start, end):
    import pyarrow.parquet as parquet

    path = tmp_path / "plain.parquet"
    _write_plain_panel(path, attrs={"custom": {"meaning": "preserved"}})
    spec = RunSpec("plain", str(path), start, end)
    general = adapter._read_parquet_panel
    monkeypatch.setattr(adapter, "_read_parquet_panel", lambda *args, **kwargs: None)
    expected = adapter.load_data(spec)
    reads, built = [], []
    original_read = parquet.read_table

    def read(*args, **kwargs):
        reads.append(kwargs)
        return original_read(*args, **kwargs)

    def spy(*args, **kwargs):
        built.append(general(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(parquet, "read_table", read)
    monkeypatch.setattr(adapter, "_read_parquet_panel", spy)
    actual = adapter.load_data(spec)
    assert built and built[-1] is not None
    _assert_exact(actual, expected)
    for left, right in zip(actual.index.codes, expected.index.codes):
        assert np.array_equal(left, right)
    if start == "2025-01-01":  # a narrow window still pushes the date filter down
        assert any(kwargs.get("filters") for kwargs in reads)


def test_arrow_panel_declines_other_layouts(tmp_path):
    path = tmp_path / "object.parquet"
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "symbol": ["A"], "C": [1.0], "sector": ["x"]})
    frame.to_parquet(path, index=False)
    assert adapter._read_parquet_panel(str(path), {}, []) is None
    frame = frame.drop(columns="sector")
    frame["date"] = frame["date"].dt.tz_localize("UTC")
    frame.to_parquet(path, index=False)
    assert adapter._read_parquet_panel(str(path), {}, []) is None


def test_rust_runs_fingerprint_the_loaded_arrays(tmp_path):
    path = tmp_path / "plain.parquet"
    _write_plain_panel(path)
    spec = RunSpec("plain", str(path), "2024-11-01", "2025-03-01")
    frame = adapter.load_data(spec)
    python = adapter.build_loaded_data_provenance(spec, frame)
    spec.engine_options = {"core": "rust"}
    rust = adapter.build_loaded_data_provenance(spec, frame)
    assert python["schema"] == "photontest.loaded-data-provenance.v1"
    assert rust["schema"] == "photontest.loaded-data-provenance.arrays-v1"
    assert rust["content_sha256"] != python["content_sha256"]
    assert {k: v for k, v in rust.items() if k not in {"schema", "content_sha256"}} == \
        {k: v for k, v in python.items() if k not in {"schema", "content_sha256"}}
    assert adapter.build_loaded_data_provenance(spec, frame.copy())["content_sha256"] == rust["content_sha256"]
    changed = frame.copy()
    changed.iloc[0, 0] += 1
    assert adapter.build_loaded_data_provenance(spec, changed)["content_sha256"] != rust["content_sha256"]


def _general_and_arrow(path, monkeypatch, start="2024-11-01", end="2025-03-01", **options):
    spec = RunSpec("layout", str(path), start, end, engine_options=options)
    arrow = adapter._read_parquet_panel
    used = []
    monkeypatch.setattr(adapter, "_read_parquet_panel",
                        lambda *args, **kwargs: used.append(arrow(*args, **kwargs)) or used[-1])
    actual = adapter.load_data(spec)
    monkeypatch.setattr(adapter, "_read_parquet_panel", lambda *args, **kwargs: None)
    return actual, adapter.load_data(spec), used[-1] is not None


def _plain_frame():
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-01"]),
                          "symbol": ["B", "A", "A"], "close": [1.0, 2.0, 3.0]})
    return frame


def test_arrow_panel_restores_pyarrow_pandas_attributes(tmp_path, monkeypatch):
    import pyarrow
    import pyarrow.parquet as parquet

    frame = _plain_frame()
    frame.attrs = {"source_symbols": ["A", "GONE"], "timeframe": "5m"}
    path = tmp_path / "attrs.parquet"
    parquet.write_table(pyarrow.Table.from_pandas(frame, preserve_index=False), path)
    actual, expected, used = _general_and_arrow(path, monkeypatch)
    assert used
    _assert_exact(actual, expected)
    assert actual.attrs["timeframe"] == "5m" and actual.attrs["source_symbols"] == ["A", "GONE"]


@pytest.mark.parametrize("layout", ["Float64", "Int64", "string_symbol", "row_index"])
def test_arrow_panel_declines_extension_dtypes_and_stored_index(tmp_path, monkeypatch, layout):
    frame = _plain_frame()
    if layout in {"Float64", "Int64"}:
        frame["feature"] = pd.array([1, None, 3] if layout == "Float64" else [1, 2, 3], dtype=layout)
    elif layout == "string_symbol":
        frame["symbol"] = frame["symbol"].astype("string")
    path = tmp_path / f"{layout}.parquet"
    if layout == "row_index":
        frame.index = pd.Index([7, 8, 9], name="row_id")
    frame.to_parquet(path, index=layout == "row_index")
    actual, expected, used = _general_and_arrow(path, monkeypatch)
    assert not used
    _assert_exact(actual, expected)


def test_rust_fingerprint_falls_back_for_extension_dtypes(tmp_path):
    frame = _plain_frame()
    frame["feature"] = pd.array([1, None, 3], dtype="Int64")
    path = tmp_path / "nullable.parquet"
    frame.to_parquet(path, index=False)
    spec = RunSpec("nullable", str(path), "2024-11-01", "2025-03-01", engine_options={"core": "rust"})
    identity = adapter.build_loaded_data_provenance(spec, adapter.load_data(spec))
    assert identity["schema"] == "photontest.loaded-data-provenance.v1"


def test_arrow_panel_takes_object_typed_timestamps(tmp_path, monkeypatch):
    import pyarrow
    import pyarrow.parquet as parquet

    frame = _plain_frame()
    frame["date"] = frame["date"].astype(object)  # pandas metadata numpy_type "object"
    table = pyarrow.Table.from_pandas(frame, preserve_index=False)
    table = table.set_column(0, "date", table.column("date").cast(pyarrow.timestamp("ns")))
    path = tmp_path / "object_dates.parquet"
    parquet.write_table(table.replace_schema_metadata(table.schema.metadata), path)
    actual, expected, used = _general_and_arrow(path, monkeypatch)
    assert used
    _assert_exact(actual, expected)


def test_a_test_runs_on_a_panel_whose_stored_index_holds_plain_dates(tmp_path):
    """The crypto sample is such a file: pandas gives its Arrow days back as ``datetime.date`` objects."""
    import photontest as pt

    days = pd.bdate_range("2024-01-02", periods=40)
    close = np.linspace(100, 120, 40)
    frame = pd.DataFrame({"O": close, "H": close + 1, "L": close - 1, "C": close, "V": 1000.0, "symbol": "AAA"})
    frame.assign(date=days.date).set_index(["date", "symbol"]).to_parquet(tmp_path / "plain.parquet")
    frame.assign(date=days).set_index(["date", "symbol"]).to_parquet(tmp_path / "stamps.parquet")
    script = tmp_path / "trend.rts"
    script.write_text("Settings:\n    StartDate: Earliest\n    EndDate: Latest\n    BarSize: Daily\n\nStrategy: S\n    EntrySetup: C > C[1]\n"
                      "    ExitRule: BarsHeld >= 3\n    Quantity: 10\n")
    trades = [pt.run_rts(script, data=str(tmp_path / f"{name}.parquet"), trial_log=False,
                         engine_options={"core": "rust_only"}).results[0]["trades"] for name in ("plain", "stamps")]
    assert len(trades[0]) > 3 and [trade["pnl"] for trade in trades[0]] == [trade["pnl"] for trade in trades[1]]
