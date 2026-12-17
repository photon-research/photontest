"""P2.9: the true-WFO route + service honor the GUI's RealTest-style bar-count windows.

``WalkForwardOptimizeRequest`` has long carried ``in_sample_bars`` / ``oos_bars`` / ``step_bars`` but
the route never passed them to the service and the service never passed them to the core, so a client
that supplied bar counts had them SILENTLY DROPPED (the core fell back to the even ``n_windows``
split). These tests prove the fields are now threaded end-to-end:

* the route hands the service the bar counts off the request body, and
* the service drives the core's bar-count windowing and serializes the EXACT windows used.
"""

import importlib.util as iu

import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.walk_forward import WalkForwardService


def _research_core_present() -> bool:
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


# --------------------------------------------------------------------------- route threads the fields


@pytest.mark.asyncio
async def test_route_threads_bar_counts_to_service(tmp_path, monkeypatch):
    """The /optimizations/walk-forward route passes ``in_sample_bars`` / ``oos_bars`` / ``step_bars``
    from the request body through to ``run_walk_forward_optimize_sync`` (previously dropped)."""
    import photondesk.main as main_module
    from httpx import ASGITransport, AsyncClient

    from photondesk.db import get_connection, init_db
    from photondesk.main import app
    from photondesk.models import SessionCreate
    from photondesk.services.session_store import SessionStore
    from photondesk.services.optimization_store import OptimizationStore
    from photondesk.services.task_supervisor import TaskSupervisor

    db_path = tmp_path / "t.db"
    init_db(db_path)
    conn = get_connection(db_path)
    session_store = SessionStore(conn)
    opt_store = OptimizationStore(get_connection(db_path))
    wf_service = WalkForwardService(get_connection(db_path))
    main_module._session_store = session_store
    main_module._optimization_store = opt_store
    main_module._walk_forward_service = wf_service
    supervisor = TaskSupervisor()
    monkeypatch.setattr(main_module, '_task_supervisor', supervisor)

    session = session_store.create(SessionCreate(
        name="T",
        portfolio_config={"name": "P", "data_source": "demo_etf", "initial_capital": 100000,
                          "strategies": [{"name": "m", "entry_setup": "1", "exit_rule": "0",
                                          "max_positions": 1, "qty_type": "percent", "quantity": 0.5}]},
        data_source="demo_etf", start_date="2020-01-01", end_date="2024-01-01",
    ))

    captured: dict = {}

    def _spy(self, portfolio_config, param_space, **kwargs):
        captured.update(kwargs)
        return {"n_windows": 4, "anchored": True, "windows": [],
                "windows_used": [{"is_idx": [0, 19], "oos_idx": [20, 29]}],
                "param_history": [], "oos_equity": {"dates": [], "values": []}, "wfe_mean": None}

    monkeypatch.setattr(WalkForwardService, "run_walk_forward_optimize_sync", _spy)

    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://test")
    try:
        body = {
            "params": [{"path": "strategy.m.side", "values": ["long", "short"]}],
            "objective": "sharpe",
            "method": "genetic",
            "n_iter": 3,
            "in_sample_bars": 20, "oos_bars": 10, "step_bars": 5,
        }
        r = await client.post(f"/api/sessions/{session.id}/optimizations/walk-forward", json=body)
        assert r.status_code == 201, r.text
        payload = r.json()
        detail = await client.get(
            f"/api/sessions/{session.id}/optimizations/{payload['id']}"
        )
        assert detail.status_code == 200, detail.text
    finally:
        await client.aclose()
        await supervisor.shutdown()
        conn.close()
        main_module._session_store = None
        main_module._optimization_store = None
        main_module._walk_forward_service = None

    # The bar-count fields reached the service (NOT silently dropped).
    assert captured.get("in_sample_bars") == 20
    assert captured.get("oos_bars") == 10
    assert captured.get("step_bars") == 5
    assert captured.get("method") == "genetic"
    assert captured.get("n_iter") == 3
    assert detail.json()["id"] == payload["id"]


# --------------------------------------------------------------------------- service drives core + persists


def _regime_fixture():
    import pandas as pd

    up = [100.0 + i for i in range(150)]
    down = [250.0 - (i - 149) for i in range(150, 300)]
    closes = up + down
    dates = pd.bdate_range("2018-01-01", periods=len(closes))
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, "AAA"))
        data["O"].append(c - 0.2); data["H"].append(c + 0.5)
        data["L"].append(c - 0.5); data["C"].append(float(c)); data["V"].append(1000.0)
    return pd.DataFrame(
        data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])
    ).sort_index()


def _pc():
    return {
        "name": "WFO", "data_source": "demo_etf", "start_date": "2018-01-01",
        "end_date": "2019-12-31", "initial_capital": 100_000, "engine_options": {},
        "strategies": [{"name": "m", "side": "long", "entry_setup": "C > 0", "exit_rule": "0",
                        "max_positions": 1, "qty_type": "percent", "quantity": 0.5,
                        "vars": {"side": "long"}}],
    }


def _install_real_core(monkeypatch, df):
    """Wire the service's lazy imports so the REAL core ``walk_forward_optimize`` runs against ``df``
    (its bar-count windowing is exercised), and the adapter loader hands the core our fixture."""
    from types import SimpleNamespace

    from photondesk.services import walk_forward as wf_mod
    from photondesk.services import run_manager as rm_mod

    real = wf_mod.import_research()

    def side_build_fn(portfolio_config, *, param_targets=None):
        from photontest.advanced_strategy import AdvancedStrategy

        def build(config: dict):
            side = (config or {}).get("strategy.m.side", "long")
            s = AdvancedStrategy(name="m", side=side, entry_setup="C > 0", exit_rule="0",
                                 max_positions=1, qty_type="percent", quantity=0.5)
            return [s], {"liquidate_on_end": True}

        return build

    spy_ns = SimpleNamespace(
        walk_forward_optimize=real.walk_forward_optimize,
        make_build_fn=side_build_fn,
    )
    monkeypatch.setattr(wf_mod, "import_research", lambda: spy_ns)

    real_adapter = rm_mod._import_adapter()
    spy_adapter = SimpleNamespace(
        PortfolioConfig=real_adapter.PortfolioConfig,
        RunSpec=real_adapter.RunSpec,
        load_data=lambda spec: df,
    )
    monkeypatch.setattr(rm_mod, "_import_adapter", lambda: spy_adapter)
    monkeypatch.setattr(
        "photondesk.services.walk_forward._import_adapter", lambda: spy_adapter, raising=False)


@pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)
def test_service_bar_count_windows_drive_core_and_persist_used_windows(tmp_path, monkeypatch):
    init_db(tmp_path / "t.db")
    svc = WalkForwardService(get_connection(tmp_path / "t.db"))
    df = _regime_fixture()  # 300 bars
    _install_real_core(monkeypatch, df)

    result = svc.run_walk_forward_optimize_sync(
        portfolio_config=_pc(),
        param_space={"strategy.m.side": ["long", "short"]},
        objective="total_return",
        anchored=True,
        in_sample_bars=100, oos_bars=50, step_bars=50,
    )

    # bar counts WIN over the n_windows default: offsets where 100+50+offset <= 300 step 50 =>
    # offset 0,50,100,150 => 4 windows (NOT the default n_windows=3 even split).
    assert result["n_windows"] == 4
    # the EXACT windows used are serialized so the GUI request is visibly honored.
    used = result["windows_used"]
    assert used is not None and len(used) == 4
    # anchored IS starts at 0; OOS immediately follows IS and is oos_bars (50) wide.
    for w in used:
        assert w["is_idx"][0] == 0
        assert w["oos_idx"][0] == w["is_idx"][1] + 1
        assert w["oos_idx"][1] - w["oos_idx"][0] + 1 == 50
    assert [w["oos_idx"][0] for w in used] == [100, 150, 200, 250]


@pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)
def test_service_without_bar_counts_uses_even_split(tmp_path, monkeypatch):
    """Regression guard: omitting bar counts keeps the legacy even ``n_windows`` split."""
    init_db(tmp_path / "t.db")
    svc = WalkForwardService(get_connection(tmp_path / "t.db"))
    df = _regime_fixture()
    _install_real_core(monkeypatch, df)

    result = svc.run_walk_forward_optimize_sync(
        portfolio_config=_pc(),
        param_space={"strategy.m.side": ["long", "short"]},
        objective="total_return",
        n_windows=3, anchored=False,
    )
    assert result["n_windows"] == 3
    assert result["windows_used"] is not None and len(result["windows_used"]) == 3
