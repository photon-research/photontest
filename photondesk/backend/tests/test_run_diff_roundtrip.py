"""B11: a Guided -> Source (PTS) round trip must not change the run config."""

import copy
import json

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.routes.run_diff import config_diff
from photondesk.routes.sessions import _parse_and_validate_pts
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore
from photontest.pts_writer import write_pts
from photontest.examples import example_resource

# Mirrors defaultStrategy() / defaultPortfolioConfig() in
# frontend/src/types/portfolio.ts: what a Guided session stores.
GUIDED_STRATEGY = {
    "name": "Strategy_1", "position_mode": "orders", "side": "long",
    "entry_setup": "C > ma_20", "exit_rule": "C < ma_20", "setup_score": None,
    "max_positions": 5, "qty_type": "percent", "quantity": 0.2, "slippage": None,
    "indicators": ["ma"], "group": None, "entry_limit": None, "entry_stop": None,
    "exit_limit": None, "exit_stop": None, "quantity_expr": None, "exit_qty": None,
    "exit_limit_qty": None, "exit_stop_qty": None, "entry_score": None,
    "qty_final": None, "strategy_type": "dsl", "python_strategy_id": None,
    "python_parameters": {},
}


def _guided(name, data_source, strategies, engine_options=None, *, description=None, **portfolio):
    cfg = {
        "name": name, "description": description or f"{name} template.", "strategies": [],
        "initial_capital": 100000, "data_source": data_source,
        "start_date": "2020-01-01", "end_date": "2024-01-01",
        "benchmark_source": None, "engine_options": engine_options or {},
    }
    cfg.update(portfolio)
    for strat_name, entry, exit_rule, overrides in strategies:
        cfg["strategies"].append({
            **copy.deepcopy(GUIDED_STRATEGY), "name": strat_name,
            "entry_setup": entry, "exit_rule": exit_rule, **overrides,
        })
    return cfg


# Mirrors the one generated starter resource consumed by the frontend and
# installed API catalog, plus one strategy that sets every Guided-editable field.
_SHARED_STARTERS = json.loads(example_resource("strategy_library_presets.json").read_text(encoding="utf-8"))["starters"]


def _guided_from_shared(config):
    strategies = [
        (s.get("name", "Strategy_1"), s.get("entry_setup", "1"), s.get("exit_rule", "0"), s)
        for s in config["strategies"]
    ]
    return _guided(
        config["name"],
        config["data_source"],
        strategies,
        config.get("engine_options"),
        description=config.get("description"),
        start_date=config.get("start_date", "2020-01-01"),
        end_date=config.get("end_date", "2024-01-01"),
        initial_capital=config.get("initial_capital", 100000),
    )


TEMPLATE_CONFIGS = {
    starter_id: _guided_from_shared(entry["portfolio_config"])
    for starter_id, entry in _SHARED_STARTERS.items()
}
_STRUCTURED_OPTION_STARTER_SYMBOLS = {
    "atr-breakout": ("SPY", "QQQ", "IWM", "EFA"),
    "rsi-mean-reversion": ("SPY", "QQQ", "IWM", "DIA"),
}
TEMPLATE_CONFIGS["every-guided-field"] = _guided("Every Guided Field", "demo_intraday", [(
        "Full", "C > O", "C < O", {
            "side": "short", "is_tracker": False, "decision_timeframe": "1h",
            "daily_setup": "C > ma_20", "session": "RTH", "setup_score": "-C",
            "max_positions": 3, "qty_type": "shares", "quantity": 100,
            "slippage": "0.01", "group": "G1", "entry_limit": "C * 0.99",
            "entry_stop": "H + 0.01", "entry_order_tif": "day", "exit_limit": "FillPrice * 1.05",
            "exit_stop": "FillPrice * 0.95", "exit_limit_tif": "day", "exit_stop_tif": "day",
            "quantity_expr": "100", "exit_qty": "0.5", "exit_limit_qty": "0.25",
            "exit_stop_qty": "0.75", "entry_score": "C", "qty_final": "Quantity * 2",
        },
    )], {"timeframe": "5m"}, sessions={"RTH": "09:30-16:00"})


def _round_trip(cfg):
    validated, diagnostics, errored = _parse_and_validate_pts(write_pts(cfg))
    assert not errored, diagnostics
    return validated


@pytest.mark.parametrize("template_id", sorted(TEMPLATE_CONFIGS))
def test_guided_to_source_round_trip_is_config_identical(template_id):
    cfg = TEMPLATE_CONFIGS[template_id]
    assert config_diff(cfg, _round_trip(cfg)) == []


@pytest.mark.parametrize("template_id", sorted(_STRUCTURED_OPTION_STARTER_SYMBOLS))
def test_starters_with_structured_engine_options_round_trip(template_id):
    cfg = TEMPLATE_CONFIGS[template_id]
    metadata = cfg["engine_options"]["instrument_metadata_by_symbol"]
    expected_symbols = _STRUCTURED_OPTION_STARTER_SYMBOLS[template_id]
    assert metadata == {
        symbol: {"price_currency": "USD", "point_value": 1}
        for symbol in expected_symbols
    }
    text = write_pts(cfg)
    assert "instrument_metadata_by_symbol: {" in text
    validated, diagnostics, errored = _parse_and_validate_pts(text)
    assert not errored, diagnostics
    assert validated["engine_options"]["instrument_metadata_by_symbol"] == metadata
    assert not [d for d in diagnostics if d["level"] == "warning"]


def test_example_presets_round_trip_without_warnings():
    """Every research preset (target books, per-symbol metadata, sleeve allocations)."""
    from examples.strategy_library.research_presets import RESEARCH_PRESETS

    for name, preset in RESEARCH_PRESETS.items():
        cfg = copy.deepcopy(preset)
        validated, diagnostics, errored = _parse_and_validate_pts(write_pts(cfg))
        assert not errored, (name, diagnostics)
        assert not [d for d in diagnostics if d["level"] == "warning"], (name, diagnostics)
        assert config_diff(cfg, validated) == [], name


def test_absent_fields_equal_engine_defaults():
    guided = TEMPLATE_CONFIGS["momentum-demo"]
    strategy = guided["strategies"][0]
    sparse = {"name": guided["name"], "description": guided["description"],
              "data_source": "demo_etf", "initial_capital": 100000.0,
              # L4.3: bar_size daily is a Daily clock, not the default (unset), so a sparse config omits it
              "strategies": [{"name": strategy["name"], "strategy_type": "dsl",
                              **{key: strategy[key] for key in (
                                  "side", "entry_setup", "exit_rule", "setup_score", "max_positions",
                                  "qty_type", "quantity", "slippage", "indicators",
                              )}}]}
    assert config_diff(guided, sparse) == []


def test_real_difference_against_a_default_is_reported():
    guided = TEMPLATE_CONFIGS["momentum-demo"]
    changed = copy.deepcopy(guided)
    del changed["strategies"][0]["position_mode"]
    changed["strategies"][0]["bar_size"] = "weekly"
    assert config_diff(guided, changed) == [
        {"key": f"strategies[{guided['strategies'][0]['name']}].bar_size", "run_a": None, "run_b": "weekly"},
    ]


@pytest.fixture()
def run_store(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    store = RunStore(conn)
    main_module._session_store = session_store
    main_module._run_store = store
    yield session_store, store
    conn.close()
    main_module._session_store = None
    main_module._run_store = None


@pytest.mark.asyncio
async def test_rerun_diff_after_source_round_trip_shows_only_the_real_edit(run_store):
    session_store, store = run_store
    session_id = session_store.create(SessionCreate(name="B11")).id
    guided = TEMPLATE_CONFIGS["momentum-demo"]
    source_text = write_pts(guided).replace("MaxPositions: 3", "MaxPositions: 4")
    edited, _diagnostics, errored = _parse_and_validate_pts(source_text)
    assert not errored
    run_guided = store.create_run(session_id, guided, "demo_etf")
    run_same = store.create_run(session_id, _round_trip(guided), "demo_etf")
    run_edited = store.create_run(session_id, edited, "demo_etf")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        same = await client.get(f"/api/sessions/{session_id}/runs/{run_guided.id}/diff/{run_same.id}")
        diff = await client.get(f"/api/runs/{run_guided.id}/diff/{run_edited.id}")

    assert same.json()["config_diff"] == []
    assert diff.json()["config_diff"] == [
        {"key": "strategies[MomentumDemo].max_positions", "run_a": 3, "run_b": 4},
    ]
