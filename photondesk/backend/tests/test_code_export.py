"""Tests for the runnable-Python exporter service + endpoints (L13).

The exporter turns a session/run portfolio_config into a standalone, runnable
``.py`` script (examples/strategy_library template style). The service is PURE
(no photontest import needed) so it is deterministic and testable without the
engine installed.

Run with the ROOT venv:
  cd photondesk/backend && \
    .venv/bin/python -m pytest -q tests/test_code_export.py
"""

import ast

import pytest
from httpx import ASGITransport, AsyncClient

import photondesk.main as main_module
from photondesk.db import get_connection, init_db
from photondesk.main import app
from photondesk.models import SessionCreate
from photondesk.services.code_export import (
    export_portfolio_config_to_python,
    suggest_export_filename,
)
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


def _portfolio_config(name: str = "ExportTest") -> dict:
    return {
        "name": name,
        "description": "A momentum + pullback portfolio for export testing.",
        "strategies": [
            {
                "name": "MomentumCore",
                "side": "long",
                "entry_setup": "C > ma_20",
                "exit_rule": "(C < ma_20) | (bars_held >= 10)",
                "setup_score": "roc_5",
                "max_positions": 3,
                "qty_type": "percent",
                "quantity": 0.25,
                "slippage": "0.001 * fill_price",
                "indicators": ["ma", "roc"],
            },
            {
                "name": "PullbackEntry",
                "side": "long",
                "entry_setup": "(C < 0.99 * C[1]) & (rsi_7 < 40)",
                "exit_rule": "(C > fill_price * 1.015) | (bars_held >= 10)",
                "max_positions": 2,
                "qty_type": "percent",
                "quantity": 0.15,
                "indicators": ["rsi"],
                "exit_limit": "fill_price * 1.05",
                "exit_stop": "fill_price * 0.95",
                "entry_order_tif": "day",
                "exit_limit_tif": "day",
                "exit_stop_tif": "day",
            },
        ],
        "initial_capital": 100000.0,
        "data_source": "yfinance:SPY,QQQ,IWM",
        "start_date": "2018-01-01",
        "end_date": "2024-01-01",
        "benchmark_source": "yfinance:SPY",
        "engine_options": {"engine": "photon", "allocator_mode": "fast"},
    }


# --- service-level (pure, no HTTP, no photontest) ---


def test_export_returns_valid_python():
    """The generated script parses as valid Python (syntactically sound)."""
    code = export_portfolio_config_to_python(_portfolio_config())
    ast.parse(code)  # raises SyntaxError if the template is malformed


def test_export_embeds_config_round_trips():
    """The embedded PORTFOLIO_CONFIG literal round-trips to the source config.

    The script must carry the exact config it ran with so the export is
    reproducible. We extract the PORTFOLIO_CONFIG assignment from the AST and
    literal-eval it back to a dict, then check the load-bearing fields.
    """
    cfg = _portfolio_config()
    code = export_portfolio_config_to_python(cfg)
    tree = ast.parse(code)
    embedded = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "PORTFOLIO_CONFIG":
                embedded = ast.literal_eval(node.value)
                break
    assert embedded is not None, "PORTFOLIO_CONFIG assignment not found"
    assert embedded["name"] == cfg["name"]
    assert embedded["data_source"] == cfg["data_source"]
    assert embedded["start_date"] == cfg["start_date"]
    assert embedded["initial_capital"] == cfg["initial_capital"]
    assert len(embedded["strategies"]) == 2
    assert embedded["strategies"][0]["entry_setup"] == "C > ma_20"
    # Advanced order fields survive the round-trip.
    assert embedded["strategies"][1]["exit_limit"] == "fill_price * 1.05"
    assert embedded["strategies"][1]["entry_order_tif"] == "day"
    assert embedded["strategies"][1]["exit_limit_tif"] == "day"
    assert embedded["strategies"][1]["exit_stop_tif"] == "day"


def test_export_uses_managed_canonical_run_path():
    """The script reproduces the same validated RunSpec used by PhotonDesk."""
    code = export_portfolio_config_to_python(_portfolio_config())
    assert "run_full_backtest" in code
    assert "resolve_run_identity" in code
    assert "EXPECTED_DECLARED_RUN_HASH" in code
    assert "def build_run_spec" in code
    assert 'if __name__ == "__main__":' in code
    # It must NOT depend on the internal GUI adapter or v1 ResultStore.
    assert "photontest_gui" not in code
    assert "ResultStore" not in code


def test_export_handles_demo_etf_source():
    """demo_etf remains on the managed loader path used by PhotonDesk."""
    cfg = _portfolio_config()
    cfg["data_source"] = "demo_etf"
    code = export_portfolio_config_to_python(cfg)
    ast.parse(code)
    assert "'data_source': 'demo_etf'" in code
    assert "run_full_backtest" in code


def test_export_quotes_are_safe_against_injection():
    """A malicious name/expression can't break out of the string literal."""
    cfg = _portfolio_config()
    cfg["name"] = 'Evil"\n import os  # '
    cfg["strategies"][0]["entry_setup"] = 'C > ma_20"""\nos.system("rm -rf /")  #'
    code = export_portfolio_config_to_python(cfg)
    # Still valid Python and the injected code is inert (inside a data literal).
    tree = ast.parse(code)
    assert isinstance(tree, ast.Module)
    assert "os.system" not in _executable_source(tree)


def test_export_escapes_multiline_module_header():
    cfg = _portfolio_config('Bad """ name\n✓')
    code = export_portfolio_config_to_python(cfg, run_label='label """\n✓')
    ast.parse(code)


def _executable_source(tree: ast.Module) -> str:
    """Source of all nodes that are NOT inert data literals (assignments to dicts).

    A crude guard: collects function/expression bodies but skips the
    PORTFOLIO_CONFIG data literal so injected strings inside it don't count.
    """
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "PORTFOLIO_CONFIG":
                continue
        chunks.append(ast.dump(node))
    return "\n".join(chunks)


def test_suggest_filename_is_safe_and_pythonic():
    name = suggest_export_filename("My Strategy! v2 (final)")
    assert name.endswith(".py")
    stem = name[:-3]
    # A valid python-ish module stem: no spaces/punctuation that breaks a path.
    assert stem.replace("_", "").isalnum()


def test_suggest_filename_handles_empty():
    name = suggest_export_filename("")
    assert name.endswith(".py")
    assert len(name) > 3


# --- HTTP route ---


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


@pytest.mark.asyncio
async def test_export_session_route_happy_path(client, stores):
    session_store, _ = stores
    cfg = _portfolio_config()
    session = session_store.create(
        SessionCreate(
            name="ExportTest",
            portfolio_config=cfg,
            data_source="yfinance:SPY,QQQ,IWM",
            start_date="2018-01-01",
            end_date="2024-01-01",
        )
    )
    r = await client.post(f"/api/sessions/{session.id}/export-code")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"].endswith(".py")
    assert "run_full_backtest" in body["code"]
    ast.parse(body["code"])


@pytest.mark.asyncio
async def test_export_session_route_merges_effective_config(client, stores):
    """The session route exports the EFFECTIVE config (session-level overrides win)."""
    session_store, _ = stores
    cfg = _portfolio_config()
    session = session_store.create(
        SessionCreate(
            name="ExportTest",
            portfolio_config=cfg,
            data_source="yfinance:TLT",  # overrides the config's data_source
            start_date="2019-01-01",
            end_date="2023-01-01",
        )
    )
    r = await client.post(f"/api/sessions/{session.id}/export-code")
    assert r.status_code == 200, r.text
    code = r.json()["code"]
    assert "yfinance:TLT" in code
    assert "2019-01-01" in code


@pytest.mark.asyncio
async def test_export_session_not_found(client, stores):
    r = await client.post("/api/sessions/doesnotexist/export-code")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_export_session_no_config(client, stores):
    session_store, _ = stores
    session = session_store.create(SessionCreate(name="Empty"))
    r = await client.post(f"/api/sessions/{session.id}/export-code")
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_export_run_route_uses_frozen_config(client, stores):
    """The run route exports the run's frozen portfolio_config (reproducibility)."""
    session_store, run_store = stores
    cfg = _portfolio_config()
    session = session_store.create(
        SessionCreate(name="ExportTest", portfolio_config=cfg)
    )
    run = run_store.create_run(session.id, cfg, cfg["data_source"])
    r = await client.post(
        f"/api/sessions/{session.id}/runs/{run.id}/export-code"
    )
    assert r.status_code == 200, r.text
    body = r.json()
    ast.parse(body["code"])
    assert cfg["name"] in body["code"]


@pytest.mark.asyncio
async def test_export_run_not_found(client, stores):
    session_store, _ = stores
    session = session_store.create(
        SessionCreate(name="ExportTest", portfolio_config=_portfolio_config())
    )
    r = await client.post(
        f"/api/sessions/{session.id}/runs/nope/export-code"
    )
    assert r.status_code == 404


def test_export_preserves_mixed_clock_definitions_and_identity():
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.services.run_resolution import resolve_run_identity

    config = _portfolio_config()
    config['engine_options'] = {'timeframe': '1h'}
    config['data_definitions'] = {'Trend': {'expression': 'C > C[1]', 'bar_size': '1d'}}
    config['strategies'][0].update(decision_timeframe='1d', daily_setup='V > 0')
    config['strategies'][1]['decision_timeframe'] = '1h'
    namespace = {}
    exec(export_portfolio_config_to_python(config), namespace)
    embedded = namespace['PORTFOLIO_CONFIG']
    assert embedded['data_definitions'] == config['data_definitions']
    assert embedded['strategies'][0]['daily_setup'] == 'V > 0'
    assert [s['decision_timeframe'] for s in embedded['strategies']] == ['1d', '1h']
    spec = namespace['build_run_spec']()
    assert resolve_run_identity(spec).run_hash == namespace['EXPECTED_DECLARED_RUN_HASH']


def _timeframe_descriptor() -> dict:
    return {
        "data_source": "daily.csv",
        "start_date": "2017-01-01",
        "end_date": "2024-01-01",
        "options": {
            "timezone": "America/New_York",
            "calendar": "XNYS",
            "session": "rth",
            "bar_label": "close",
            "adjustment_policy": "split_adjusted",
            "sync": False,
        },
    }


def test_export_preserves_timeframe_descriptors_and_uses_managed_runner():
    config = _portfolio_config()
    descriptor = _timeframe_descriptor()
    config["engine_options"]["tf_data"] = {"1d": descriptor}

    code = export_portfolio_config_to_python(config)
    tree = ast.parse(code)
    namespace = {}
    exec(compile(tree, "<export>", "exec"), namespace)

    assert namespace["PORTFOLIO_CONFIG"]["engine_options"]["tf_data"]["1d"] == (
        descriptor
    )
    spec = namespace["build_run_spec"]()
    assert spec.engine_options["tf_data"]["1d"] == descriptor
    assert "run_full_backtest" in code
    assert "run_descriptor_backtest" not in code
    assert "DataFrame(" not in code
    assert "pandas.DataFrame" not in code


def test_python_export_preserves_tracker_role_and_declared_identity():
    from photontest.app_services.services.run_resolution import resolve_run_identity
    config = _portfolio_config()
    config["strategies"][1]["is_tracker"] = True
    namespace = {}
    exec(export_portfolio_config_to_python(config), namespace)
    embedded = namespace["PORTFOLIO_CONFIG"]
    assert not embedded["strategies"][0]["is_tracker"]
    assert embedded["strategies"][1]["is_tracker"] is True
    spec = namespace["build_run_spec"]()
    assert resolve_run_identity(spec).run_hash == namespace["EXPECTED_DECLARED_RUN_HASH"]
    embedded["strategies"][1]["is_tracker"] = False
    assert resolve_run_identity(namespace["build_run_spec"]()).run_hash != namespace["EXPECTED_DECLARED_RUN_HASH"]
