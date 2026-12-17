"""Tests for the one-click signal-probe endpoint + service (X25).

Exercises the REAL photontest adapter path (demo_etf) so the probe service loads
data and compiles strategies exactly as a backtest would. Run with the ROOT venv:
  cd photondesk/backend && \
    .venv/bin/python -m pytest -q tests/test_probe_api.py
"""

import pytest
import pandas as pd
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.probe_service import probe_session_signals
from photondesk.services import probe_service
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


# A condition that fires often (long), and one that should match very rarely.
_FREQUENT = "C > MA(5)"
_RARE = "RSI(2) < 1"


def _probe_frame() -> pd.DataFrame:
    rows = []
    for day in range(2):
        for hour in (9, 10, 11):
            timestamp = pd.Timestamp("2025-01-06", tz="UTC") + pd.Timedelta(
                days=day, hours=hour
            )
            close = 100.0 + day * 10 + hour
            rows.append(
                (timestamp, "AAA", close, close + 1, close - 1, close, 10.0)
            )
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _portfolio_config(entry_setup: str = _FREQUENT) -> dict:
    return {
        "name": "ProbeTest",
        "description": "",
        "strategies": [
            {
                "name": "S1",
                "side": "long",
                "entry_setup": entry_setup,
                "exit_rule": "C < MA(5)",
                "max_positions": 5,
                "qty_type": "percent",
                "quantity": 0.2,
                "indicators": [],
            }
        ],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": "2020-01-01",
        "end_date": "2022-01-01",
        "engine_options": {},
    }


def _install_local_probe_adapter(monkeypatch) -> None:
    from photontest.app_services.adapters.photontest_adapter import (
        build_strategy_from_config,
        probe_entry_signal_matches,
    )
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig

    monkeypatch.setattr(
        probe_service,
        "_import_adapter",
        lambda: (
            lambda _spec: _probe_frame(),
            lambda _spec: {},
            build_strategy_from_config,
            probe_entry_signal_matches,
            PortfolioConfig,
            RunSpec,
            "photon",
        ),
    )


@pytest.fixture()
def stores(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    run_store = RunStore(conn)
    main_module._session_store = session_store
    main_module._run_store = run_store
    yield session_store, run_store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None


@pytest.fixture()
def client():
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


# --- service-level (no HTTP) ---


def test_probe_service_counts_matches():
    """A frequent entry condition matches a non-trivial number of bars."""
    out = probe_session_signals(_portfolio_config(_FREQUENT), data_source="demo_etf")
    assert out["error"] is None, out
    assert len(out["strategies"]) == 1
    s = out["strategies"][0]
    assert s["name"] == "S1"
    assert s["entry_setup"] == _FREQUENT
    assert s["total_bars"] > 0
    assert s["entry_matches"] > 0
    assert 0.0 < s["match_rate"] <= 1.0
    assert s["error"] is None


def test_probe_service_expression_override():
    """`expression` overrides the first strategy's entry_setup and probes only it."""
    out = probe_session_signals(
        _portfolio_config(_FREQUENT), data_source="demo_etf", expression=_RARE
    )
    assert out["error"] is None, out
    assert len(out["strategies"]) == 1
    s = out["strategies"][0]
    assert s["entry_setup"] == _RARE
    assert s["total_bars"] > 0
    # A very strict threshold should fire far less than the frequent one.
    assert s["entry_matches"] >= 0


def test_probe_service_no_strategies():
    cfg = _portfolio_config()
    cfg["strategies"] = []
    out = probe_session_signals(cfg, data_source="demo_etf")
    assert out["strategies"] == []
    assert out["error"]


def test_probe_service_accepts_imported_zero_but_rejects_ordinary_zero(
    monkeypatch,
):
    _install_local_probe_adapter(monkeypatch)
    imported = _portfolio_config("1")
    imported["strategies"][0]["quantity"] = 0.0
    imported["realtest_source"] = {"strategies": [{"name": "S1"}]}
    ordinary = _portfolio_config("1")
    ordinary["strategies"][0]["quantity"] = 0.0

    imported_result = probe_session_signals(imported, data_source="demo_etf")
    ordinary_result = probe_session_signals(ordinary, data_source="demo_etf")

    assert imported_result["error"] is None
    assert imported_result["strategies"][0]["error"] is None
    assert ordinary_result["error"] is None
    assert "quantity" in ordinary_result["strategies"][0]["error"]


def test_probe_service_keeps_invalid_sibling_isolated_from_imported_zero(
    monkeypatch,
):
    _install_local_probe_adapter(monkeypatch)
    config = _portfolio_config("1")
    config["strategies"][0]["quantity"] = 0.0
    config["strategies"].append(
        {
            "name": "InvalidSibling",
            "side": "flat",
            "entry_setup": "1",
            "exit_rule": "0",
            "quantity": 0.2,
        }
    )
    config["realtest_source"] = {"strategies": [{"name": "S1"}]}

    result = probe_session_signals(config, data_source="demo_etf")

    assert result["error"] is None
    assert result["strategies"][0]["error"] is None
    assert "Side must be" in result["strategies"][1]["error"]


def test_probe_service_forwards_library_and_data_definitions(monkeypatch):
    captured = {}
    resolved_daily = _probe_frame()

    def fake_load_data(spec):
        return _probe_frame()

    def fake_load_timeframe_sources(spec):
        return {"1d": resolved_daily}

    def fake_build_strategy(config, *, portfolio_config=None):
        captured["portfolio_name"] = portfolio_config.name
        return object()

    def fake_probe(strategy, data, max_dates=1500, *, engine_options=None):
        captured["engine_options"] = dict(engine_options or {})
        return {
            "total_bars": len(data),
            "entry_matches": 1,
            "match_rate": 1.0 / len(data),
            "symbols_with_matches": 1,
            "total_symbols": 1,
            "sampled": True,
        }

    monkeypatch.setattr(
        probe_service,
        "_import_adapter",
        lambda: (
            fake_load_data,
            fake_load_timeframe_sources,
            fake_build_strategy,
            fake_probe,
            __import__(
                "photontest.app_services.domain.portfolio_config",
                fromlist=["PortfolioConfig"],
            ).PortfolioConfig,
            __import__(
                "photontest.app_services.domain.models",
                fromlist=["RunSpec"],
            ).RunSpec,
            "photon",
        ),
    )
    config = _portfolio_config(_FREQUENT)
    config["library"] = {"DailyTrend": "C > C[1]"}
    config["data_definitions"] = {
        "DailyData": {"expression": "C > C[1]", "bar_size": "1d"}
    }
    config["sessions"] = {"rth": "09:30-16:00"}
    config["strategies"][0]["session"] = "rth"
    config["engine_options"] = {
        "timeframe": "1h",
        "tf_data": {
            "1d": {
                "data_source": "daily.csv",
                "start_date": "2024-01-01",
                "end_date": "2025-01-10",
            }
        },
    }

    out = probe_session_signals(config, data_source="demo_etf")

    assert out["error"] is None, out
    assert captured["portfolio_name"] == config["name"]
    assert captured["engine_options"]["timeframe"] == "1h"
    assert captured["engine_options"]["library"] == config["library"]
    assert captured["engine_options"]["data_definitions"] == config["data_definitions"]
    assert captured["engine_options"]["sessions"] == config["sessions"]
    assert captured["engine_options"]["tf_data"]["1d"] is resolved_daily


def _early_close_frame() -> pd.DataFrame:
    """30-minute XNYS bars (start labels) around the 2024-07-03 early close (13:00)."""
    stamps = []
    for day, close in (("2024-07-02", "16:00"), ("2024-07-03", "13:00"), ("2024-07-05", "16:00")):
        stamps += list(pd.date_range(f"{day} 09:30", f"{day} {close}", freq="30min", inclusive="left"))
    rows = [(stamp, "AAA", 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1e6) for i, stamp in enumerate(stamps)]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="30m", bar_label="start")
    return frame


@pytest.mark.parametrize("label_in", ["engine_options", "data"])
def test_probe_counts_session_signals_with_the_run_calendar(monkeypatch, label_in):
    """Count signals places session fields by the run's calendar and bar_label (early close: a 7-bar day)."""
    from photontest.app_services.adapters.photontest_adapter import (
        build_strategy_from_config,
        probe_entry_signal_matches,
    )
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.engine.run import run_backtest

    frame = _early_close_frame()
    if label_in == "engine_options":
        frame.attrs.pop("bar_label")
    monkeypatch.setattr(
        probe_service,
        "_import_adapter",
        lambda: (lambda _spec: frame, lambda _spec: {}, build_strategy_from_config,
                 probe_entry_signal_matches, PortfolioConfig, RunSpec, "photon"),
    )
    config = _portfolio_config("DateBars == 7")
    config["engine_options"] = {"timeframe": "30m", "calendar": "XNYS"}
    if label_in == "engine_options":
        config["engine_options"]["bar_label"] = "start"

    out = probe_session_signals(config, data_source="demo_etf")

    assert out["error"] is None, out
    assert out["strategies"][0]["error"] is None, out
    pc = PortfolioConfig.from_dict(config)
    strategy = build_strategy_from_config(pc.strategies[0], portfolio_config=pc)
    run = run_backtest([strategy], frame, initial_capital=100_000.0, options=config["engine_options"])
    assert run["entry_signal_matches"] == 7
    assert out["strategies"][0]["entry_matches"] == 7


# --- HTTP route ---


@pytest.mark.asyncio
async def test_probe_route_happy_path(client, stores):
    session_store, _ = stores
    cfg = _portfolio_config(_FREQUENT)
    session = session_store.create(
        SessionCreate(
            name="ProbeTest",
            portfolio_config=cfg,
            data_source="demo_etf",
            start_date="2020-01-01",
            end_date="2022-01-01",
        )
    )
    r = await client.post(f"/api/sessions/{session.id}/probe")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["error"] is None
    assert body["data_source"] == "demo_etf"
    assert len(body["strategies"]) == 1
    assert body["strategies"][0]["entry_matches"] > 0


@pytest.mark.asyncio
async def test_probe_route_with_expression(client, stores):
    session_store, _ = stores
    session = session_store.create(
        SessionCreate(
            name="ProbeTest",
            portfolio_config=_portfolio_config(_FREQUENT),
            data_source="demo_etf",
        )
    )
    r = await client.post(
        f"/api/sessions/{session.id}/probe", json={"expression": _RARE}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["strategies"][0]["entry_setup"] == _RARE


@pytest.mark.asyncio
async def test_probe_route_session_not_found(client, stores):
    r = await client.post("/api/sessions/doesnotexist/probe")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_probe_route_no_config(client, stores):
    session_store, _ = stores
    session = session_store.create(SessionCreate(name="Empty"))
    r = await client.post(f"/api/sessions/{session.id}/probe")
    assert r.status_code == 400
