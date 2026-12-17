"""Imported supplied stock data through config persistence and managed execution."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.config_schema import ConfigError
from photontest.loader import load
from photontest.realtest_execution import load_ohlcv_csv, select_import_csv_recipe
from photontest.realtest_source_models import RealTestSourceModel
from photontest.rts_import import import_rts


def _inputs(tmp_path, *, entry='Event(7) > 0 and ?Sector = "tech"',
            score="InfoShares", exit_rule="BarsHeld >= 1", extra_imports=""):
    dates = pd.bdate_range("2024-01-02", periods=12)
    bars = tmp_path / "bars.csv"
    pd.DataFrame([
        {"Date": day.date().isoformat(), "Symbol": symbol,
         "Open": base + index, "High": base + index + 1, "Low": base + index - 1,
         "Close": base + index + .5, "Volume": 1000}
        for index, day in enumerate(dates) for symbol, base in (("AAA", 100), ("BBB", 200))
    ]).to_csv(bars, index=False)
    events = tmp_path / "events.csv"
    pd.DataFrame([
        {"Symbol": "AAA", "Date": dates[0].date(), "Type": 7, "Value": 3, "Time": "before_open"},
        {"Symbol": "AAA", "Date": dates[3].date(), "Type": 7, "Value": 0, "Time": "before_open"},
        {"Symbol": "AAA", "Date": dates[6].date(), "Type": 7, "Value": 1, "Time": "after_close"},
        {"Symbol": "AAA", "Date": dates[10].date(), "Type": 7, "Value": 1, "Time": "before_open"},
        {"Symbol": "BBB", "Date": dates[1].date(), "Type": 8, "Value": 99, "Time": "before_open"},
        {"Symbol": "AAA", "Date": dates[3].date(), "Type": -1, "Value": .5, "Time": "before_open"},
    ]).to_csv(events, index=False)
    first = tmp_path / "info_first.csv"
    first.write_text("Symbol,Sector,Industry,Name,Shares,Float,GICS,DelistDate\n"
                     "AAA,Tech,Software,Alpha,123456789.5,50.25,10101010,\n"
                     "BBB,Finance,Banking,Beta,200,0,20202020,\n", encoding="utf-8")
    second = tmp_path / "info_second.csv"
    second.write_text("Symbol,Currency,Exchange\nAAA,USD,NYSE\nBBB,USD,NASDAQ\n", encoding="utf-8")
    source = tmp_path / "stock.rts"
    source.write_text(
        "Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n"
        "    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n    BarSize: Daily\n"
        "    EventListFile: events.csv\n    SymInfoFile: info_first.csv\n"
        "    SymInfo: info_second.csv\n" + extra_imports +
        "Settings:\n    StartDate: 2024-01-02\n    EndDate: 2024-01-17\n"
        "    AccountSize: 10000\n    EndOfTestExits: True\n"
        "Strategy: Supplied\n    Side: Long\n"
        f"    EntrySetup: {entry}\n    SetupScore: {score}\n    ExitRule: {exit_rule}\n"
        "    Quantity: 2\n    QtyType: Shares\n    MaxPositions: 1\n",
        encoding="utf-8",
    )
    return source, bars, events, dates


def _persisted_config(source):
    config = load(source)
    # These synthetic bars explicitly represent USD cash equities. Descriptive
    # Currency metadata is not the authority for execution/accounting economics.
    config.engine_options["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1},
        "BBB": {"price_currency": "USD", "point_value": 1},
    }
    return PortfolioConfig.from_dict(json.loads(json.dumps(config.to_dict())))


def _spec(config, *, start=None, mode="off", options=None):
    return RunSpec(config.name, config.data_source, start or config.start_date, config.end_date,
                   initial_capital=config.initial_capital,
                   engine_options={**config.engine_options, "realtest_source": config.realtest_source,
                                   "use_portfolio_config": True,
                                   "portfolio_config_json": json.dumps(config.to_dict()),
                                   "fee_bps": 0, "slippage_bps": 0, "bar_core": mode,
                                   **(options or {})})


def _direct_frame(config, bars):
    from photontest.data import bind_realtest_stock_data

    recipe = select_import_csv_recipe(config.to_dict(), data_path=str(bars))
    frame = load_ohlcv_csv(bars, recipe=recipe, source_bar_size="Daily")
    return bind_realtest_stock_data(frame, config)


def _trade_tuples(result, *, before=None):
    return [
        (row["strategy"], row["symbol"], str(row["entry_date"]), str(row["exit_date"]),
         float(row["shares"]), float(row["entry_price"]), float(row["exit_price"]), float(row["pnl"]))
        for row in result["trades"]
        if before is None or pd.Timestamp(row["exit_date"]) <= before
    ]


def _run(config, frame, monkeypatch, mode, *, options=None):
    import photontest.engine.run as run_module

    paths = []
    original = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    with monkeypatch.context() as scoped:
        scoped.setattr(run_module, "run_simulation", capture)
        result = adapter.run_backtest(_spec(config, mode=mode, options=options), frame,
                                      portfolio_config=config)
    assert paths == (["core"] if mode == "auto" else [None]), paths
    dates = frame.index.get_level_values("date").unique().sort_values()
    for trade in result["trades"]:
        for key in ("entry_date", "exit_date"):
            if isinstance(trade[key], (int, np.integer)):
                trade[key] = dates[int(trade[key])].isoformat()
    return result


def test_import_roundtrip_managed_frame_matches_direct_reader_and_only_requested_fields(tmp_path):
    source, bars, _events, dates = _inputs(tmp_path)
    raw, notes = import_rts(source)
    assert not [note.message for note in notes if note.level == "error"]
    bindings = raw["engine_options"]["realtest_data_bindings"]
    assert bindings["events"] == [
        {"type": 7, "latest": False, "column": "_rt_event_7_0"},
        {"type": -1, "latest": False, "column": "_rt_event_m1_0"},
    ]
    assert {tuple(sorted(item.items())) for item in bindings["metadata"]} == {
        tuple(sorted({"column": "_rt_meta_0", "field": "Sector", "op": "==", "value": "tech"}.items())),
        tuple(sorted({"column": "InfoShares", "field": "Shares", "kind": "number"}.items())),
    }
    assert "Event(" not in raw["strategies"][0]["entry_setup"]
    assert "Sector" not in raw["strategies"][0]["entry_setup"]
    config = _persisted_config(source)
    assert config.engine_options["realtest_data_bindings"] == bindings
    managed = adapter.load_data(_spec(config))
    direct = _direct_frame(config, bars)
    pd.testing.assert_frame_equal(managed, direct, check_flags=False)
    assert set(managed.columns) == {"O", "H", "L", "C", "V", "_rt_event_7_0", "_rt_meta_0", "InfoShares",
                                    "_rt_event_m1_0", "dividend"}
    assert managed.xs("AAA", level="symbol")["InfoShares"].eq(123456789.5).all()
    assert managed.xs("BBB", level="symbol")["_rt_meta_0"].eq(0).all()
    assert managed.loc[(dates[6], "AAA"), "_rt_event_7_0"] == 0
    assert managed.loc[(dates[7], "AAA"), "_rt_event_7_0"] == 1


def test_latest_events_bind_before_managed_date_crop_and_carry_zero(tmp_path):
    source, _bars, _events, dates = _inputs(tmp_path, entry="Event(7,1) >= 0", score="C")
    config = _persisted_config(source)
    frame = adapter.load_data(_spec(config, start=dates[1].date().isoformat()))
    latest = frame.xs("AAA", level="symbol")["_rt_event_7_1"]
    assert latest.iloc[0] == 3
    assert latest.loc[dates[3]] == latest.loc[dates[4]] == 0
    assert "_rt_event_7_0" not in frame


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_explicit_metadata_group_and_numbers_use_managed_loader(tmp_path, monkeypatch, mode):
    source, _bars, _events, _dates = _inputs(
        tmp_path, entry='?Currency = "usd" and InfoFloat >= 0 and InfoGICS > 0',
        score="#Rank #BySect C",
    )
    config = _persisted_config(source)
    frame = adapter.load_data(_spec(config))
    assert set(frame.columns) == {"O", "H", "L", "C", "V", "_rt_meta_0", "InfoFloat", "InfoGICS", "sector",
                                  "_rt_event_m1_0", "dividend"}
    assert frame.xs("AAA", level="symbol")["sector"].eq("tech").all()
    assert frame.xs("AAA", level="symbol")["InfoGICS"].eq(10101010).all()
    assert frame.xs("AAA", level="symbol")["InfoFloat"].eq(50.25).all()
    result = _run(config, frame, monkeypatch, mode)
    assert result["trades"]


def test_requested_numeric_info_survives_float32_cache_exactly(tmp_path):
    from photontest.shared_cache import SharedDataCache

    source, _bars, _events, _dates = _inputs(
        tmp_path, entry="InfoShares > 0 and InfoFloat >= 0 and InfoGICS > 0 and InfoDelist >= 0", score="C",
    )
    info = tmp_path / "info_first.csv"
    info.write_text(info.read_text().replace("50.25,10101010,", "50.123456789,30101011,2025-01-21"), encoding="utf-8")
    config = _persisted_config(source)
    cache = SharedDataCache.from_df(adapter.load_data(_spec(config)), dtype="float32")
    aaa = cache.symbol_to_col["AAA"]
    for column, expected in (("InfoShares", 123456789.5), ("InfoFloat", 50.123456789),
                             ("InfoGICS", 30101011.0), ("InfoDelist", 20250121.0)):
        matrix = cache.extra_matrices[column]
        assert matrix.dtype == np.float64
        assert np.all(matrix[:, aaa] == expected)


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize("directive", ["BySect", "ByIndu"])
def test_native_case_insensitive_groups_rank_together_in_loop_and_core(tmp_path, monkeypatch, mode, directive):
    source, _bars, _events, _dates = _inputs(tmp_path, entry=f"#Rank #{directive} C = 2", score="C")
    info = tmp_path / "info_first.csv"
    info.write_text(info.read_text().replace("BBB,Finance,Banking", "BBB,tech,software"))
    config = _persisted_config(source)
    result = _run(config, adapter.load_data(_spec(config)), monkeypatch, mode)
    assert result["trades"]
    assert {trade["symbol"] for trade in result["trades"]} == {"AAA"}


def test_bindings_run_managed_and_direct_with_identical_loop_and_actual_core_trades(tmp_path, monkeypatch):
    source, bars, _events, _dates = _inputs(tmp_path)
    config = _persisted_config(source)
    managed, direct = adapter.load_data(_spec(config)), _direct_frame(config, bars)
    baseline = None
    for frame in (managed, direct):
        for mode in ("off", "auto"):
            trades = _trade_tuples(_run(config, frame, monkeypatch, mode))
            assert trades, "feature fixture must actually trade"
            if baseline is None:
                baseline = trades
            assert trades == baseline
    # Compare the complete terminal ledger; same-date terminal liquidation is
    # intentionally retained rather than filtered out of the trade tuples.
    assert any(pd.Timestamp(row[2]).date() == pd.Timestamp(row[3]).date()
               for row in baseline), baseline


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_frozen_manifest_path_uses_stock_bindings_and_actual_core(tmp_path, monkeypatch, mode):
    import photontest.engine.run as run_module
    from photontest.realtest_artifacts import FIXTURE_MANIFEST_SCHEMA_VERSION, file_identity, write_json_artifact
    from photontest.realtest_execution import RealTestExecutionRequest, run_realtest_imported_case

    source, bars, _events, _dates = _inputs(tmp_path)
    config = _persisted_config(source)
    manifest = write_json_artifact(tmp_path / "fixture.json", {
        "schema_version": FIXTURE_MANIFEST_SCHEMA_VERSION, "fixture_id": "supplied-stock-local",
        "source": file_identity(source).to_dict(), "data": file_identity(bars).to_dict(),
        "symbols": ["AAA", "BBB"], "initial_capital": "10000",
        "engine_options": {"bar_core": mode,
                           "instrument_metadata_by_symbol": config.engine_options["instrument_metadata_by_symbol"]},
    })
    paths = []
    original = run_module.run_simulation
    def capture(*args, **kwargs):
        state = original(*args, **kwargs)
        paths.append(state.core_path)
        return state
    monkeypatch.setattr(run_module, "run_simulation", capture)
    result = run_realtest_imported_case(RealTestExecutionRequest(source, manifest, tmp_path / "output"))
    assert result.status == "completed", result.blocked_reasons
    assert paths == (["core"] if mode == "auto" else [None])
    artifact = json.loads(result.artifact_paths["source-import.json"].read_text())
    assert not artifact["data_requirements"]["missing_columns"]
    assert {"_rt_event_7_0", "_rt_meta_0", "InfoShares"} <= set(artifact["data_requirements"]["present_columns"])


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_future_event_perturbation_does_not_change_earlier_trades(tmp_path, monkeypatch, mode):
    source, _bars, events, dates = _inputs(tmp_path)
    config = _persisted_config(source)
    cutoff = dates[5]
    original = _run(config, adapter.load_data(_spec(config)), monkeypatch, mode)
    event_rows = pd.read_csv(events)
    future = pd.to_datetime(event_rows["Date"]) > cutoff
    event_rows.loc[future & (event_rows["Type"] == 7), "Value"] = 0
    event_rows.to_csv(events, index=False)
    perturbed = _run(config, adapter.load_data(_spec(config)), monkeypatch, mode)
    assert _trade_tuples(original, before=cutoff)
    assert _trade_tuples(perturbed, before=cutoff) == _trade_tuples(original, before=cutoff)


def test_dividend_and_event_alias_have_one_authoritative_series_with_native_cash_policy(tmp_path):
    source, _bars, _events, dates = _inputs(
        tmp_path, entry="Dividend >= 0 and Event(-1) >= 0", score="C", exit_rule="0",
    )
    config = _persisted_config(source)
    assert config.engine_options["corporate_action_policy"] == "raw_with_separate_actions"
    assert config.engine_options["realtest_data_bindings"]["events"] == [
        {"type": -1, "latest": False, "column": "_rt_event_m1_0"},
    ]
    frame = adapter.load_data(_spec(config))
    pd.testing.assert_series_equal(frame["dividend"], frame["_rt_event_m1_0"], check_names=False)
    assert frame.loc[(dates[3], "AAA"), "dividend"] == .5
    assert frame["dividend"].sum() == .5


@pytest.mark.parametrize("mode", ["off", "auto"])
@pytest.mark.parametrize("read_aliases", [False, True])
def test_authored_dividend_credits_cash_once_unless_ignored(tmp_path, monkeypatch, mode, read_aliases):
    source, _bars, _events, _dates = _inputs(
        tmp_path, entry='?Sector = "Tech"' + (' and Dividend >= 0 and Event(-1) >= 0' if read_aliases else ''),
        score="C", exit_rule="0",
    )
    config = _persisted_config(source)
    frame = adapter.load_data(_spec(config))
    implicit = _run(config, frame, monkeypatch, mode)
    separate = _run(config, frame, monkeypatch, mode, options={
        "corporate_action_policy": "separate_actions", "adjustment_policy": "raw",
    })
    ignored_config = PortfolioConfig.from_dict(config.to_dict())
    ignored_config.strategies[0].ignore_dividends = True
    ignored = _run(ignored_config, frame, monkeypatch, mode)
    assert len(implicit["trades"]) == len(separate["trades"]) == len(ignored["trades"]) == 1
    assert implicit["trades"][0]["symbol"] == "AAA"
    np.testing.assert_array_equal(implicit["equity_curve"], separate["equity_curve"])
    trade = implicit["trades"][0]
    price_profit = trade["shares"] * (trade["exit_price"] - trade["entry_price"])
    assert trade["shares"] == 2
    assert float(implicit["equity_curve"][-1]) == pytest.approx(config.initial_capital + price_profit + 1.0)
    assert float(ignored["equity_curve"][-1]) == pytest.approx(config.initial_capital + price_profit)


def test_conflicting_supplied_dividend_sources_refuse(tmp_path):
    source, bars, _events, dates = _inputs(
        tmp_path, entry="Dividend >= 0 and Event(-1) >= 0", score="C",
    )
    raw = pd.read_csv(bars)
    raw["dividend"] = 0.0
    raw.loc[(raw["Date"] == dates[3].date().isoformat()) & (raw["Symbol"] == "AAA"), "dividend"] = .75
    raw.to_csv(bars, index=False)
    config = _persisted_config(source)
    from photontest.data import bind_realtest_stock_data
    supplied = load_ohlcv_csv(bars)
    with pytest.raises(ValueError, match="(?i)conflict.*dividend|dividend.*conflict"):
        bind_realtest_stock_data(supplied, config)


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_ordered_membership_survives_import_and_config_roundtrip(tmp_path, monkeypatch, mode):
    source, _bars, _events, _dates = _inputs(tmp_path, entry="C > 0", score="C",
                                          extra_imports='    IncludeList: AAA {"First"}\n    IncludeList: AAA, BBB {"Second"}\n')
    config = _persisted_config(source)
    model = RealTestSourceModel.from_dict(config.realtest_source)
    assert [item.name for item in model.ordered_include_lists] == ["First", "Second"]
    assert model.first_list_number("aaa") == 1
    assert model.first_list_number("BBB") == 2
    assert model.is_in_list("AAA", "second") and model.is_in_list("BBB", 2)
    assert not model.is_in_list("BBB", 1)
    frame = adapter.load_data(_spec(config))
    membership = frame.index.get_level_values("symbol").map(lambda symbol: float(model.is_in_list(symbol, 1)))
    assert membership.tolist() == [1.0, 0.0] * 12
    # WS_LANG owns InList formula lowering. Exercise this workstream's payload
    # through its accessor and an ordinary numeric extra in both execution paths.
    frame["list_member"] = membership.to_numpy()
    config.strategies[0].entry_setup = "list_member > 0"
    result = _run(config, frame, monkeypatch, mode)
    assert result["trades"] and {row["symbol"] for row in result["trades"]} == {"AAA"}


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_supplied_flexdata_membership_managed_roundtrip_preserves_holdings_and_history(tmp_path, monkeypatch, mode):
    import sys
    from types import SimpleNamespace
    import photontest.data as data_module

    source, bars, _events, dates = _inputs(tmp_path, entry="InSPX > 0", score="C", exit_rule="0")
    config = _persisted_config(source)
    frozen = load_ohlcv_csv(bars)
    config.data_source = "flexdata"
    # Explicit Photon source substitution with supplied identities; this does
    # not admit a native Norgate import or a vendor watchlist name.
    config.realtest_source["import_sources"] = [{
        "DataSource": "FlexData", "IncludeList": ["AAA, BBB"], "Constituency": "$SPX",
    }]
    config.engine_options["realtest_data_bindings"] = {"membership": {
        "dates": [day.date().isoformat() for day in dates],
    }}
    config = PortfolioConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    monkeypatch.setattr(data_module, "load_flexdata", lambda symbols, **kwargs: frozen.copy())
    pairs = pd.MultiIndex.from_product([dates[:3], ["AAA"]], names=["date", "symbol"])
    monkeypatch.setitem(sys.modules, "photondata", SimpleNamespace(index_membership=lambda *args, **kwargs: pairs))
    managed = adapter.load_data(_spec(config))
    from photontest.data import load_realtest_stock_recipe
    direct = load_realtest_stock_recipe(config.realtest_source["import_sources"][0],
                                       bindings=config.engine_options["realtest_data_bindings"])
    pd.testing.assert_frame_equal(managed, direct)
    original = _run(config, managed, monkeypatch, mode)
    assert managed.index.equals(frozen.index)
    assert managed.loc[(dates[3], "AAA"), "InSPX"] == 0
    assert len(original["trades"]) == 1
    assert original["trades"][0]["symbol"] == "AAA"
    assert pd.Timestamp(original["trades"][0]["exit_date"]) == dates[-1]
    pairs = pairs.append(pd.MultiIndex.from_product([dates[7:], ["BBB"]], names=["date", "symbol"]))
    perturbed = _run(config, adapter.load_data(_spec(config)), monkeypatch, mode)
    np.testing.assert_array_equal(original["equity_curve"][:7], perturbed["equity_curve"][:7])


@pytest.mark.parametrize("expression,message", [
    ("?Sector", "(?i)string|literal.*predicate"),
    ("?TRBC = \"Tech\"", "(?i)TRBC|unsupported.*metadata"),
    ("F.epsactualq > 0", "(?i)fundamental|F\\.epsactualq"),
])
def test_unproved_metadata_and_fundamental_forms_refuse_precisely(tmp_path, expression, message):
    source, _bars, _events, _dates = _inputs(tmp_path, entry=expression, score="C")
    with pytest.raises((ConfigError, ValueError), match=message):
        load(source)


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_native_settled_info_delist_reaches_loop_and_core(tmp_path, monkeypatch, mode):
    source, bars, _events, _dates = _inputs(tmp_path, entry="InfoDelist = 20250121", score="C")
    (tmp_path / "info_first.csv").write_text("Symbol,DelistDate\nAAA,2025-01-21\nBBB,\n")
    config = _persisted_config(source)
    panel = _direct_frame(config, bars)
    assert panel.xs("AAA", level="symbol")["InfoDelist"].eq(20250121).all()
    assert panel.xs("BBB", level="symbol")["InfoDelist"].eq(0).all()
    run = _run(config, panel, monkeypatch, mode)
    assert run["trades"]
    assert all(trade["symbol"] == "AAA" for trade in run["trades"])
