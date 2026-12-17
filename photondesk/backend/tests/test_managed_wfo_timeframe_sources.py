"""Managed child timeframe sources reach true-WFO candidates without serialization."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from photondesk.db import get_connection, init_db
from photondesk.services import walk_forward as wf_module
from photondesk.services.walk_forward import WalkForwardService


def _frame(timeframe: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {column: [100.0] for column in ("O", "H", "L", "C", "V")},
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2025-01-03"), "SYNTH")],
            names=["date", "symbol"],
        ),
    )
    frame.attrs["timeframe"] = timeframe
    return frame


def _service(tmp_path) -> WalkForwardService:
    db_path = tmp_path / "managed-wfo.db"
    init_db(db_path)
    return WalkForwardService(get_connection(db_path))


def test_true_wfo_resolves_managed_sources_once_and_binds_shared_frames(
    tmp_path, monkeypatch
):
    """Each candidate gets copied options with the same resolved child frame mapping."""
    candidate_build = pytest.importorskip("photontest.research.optimizer").CandidateBuild
    descriptor = {
        "data_source": "daily.csv",
        "start_date": "2025-01-03",
        "end_date": "2025-01-07",
        "options": {"bar_label": "end"},
    }
    saved_config = {
        "name": "ManagedWFO",
        "data_source": "fine.csv",
        "start_date": "2025-01-06",
        "end_date": "2025-01-07",
        "initial_capital": 100_000,
        "library": {"DailyClose": "C[1]"},
        "engine_options": {"tf_data": {"1d": descriptor}, "shared_cash": True},
        "strategies": [
            {
                "name": "daily",
                "entry_setup": "DailyClose > 0",
                "exit_rule": "False",
                "max_positions": 1,
                "qty_type": "shares",
                "quantity": 1,
            }
        ],
    }
    primary = _frame("1h")
    daily = _frame("1d")
    seen: dict[str, object] = {}

    real_adapter = __import__(
        "photontest.app_services.adapters.photontest_adapter",
        fromlist=["PortfolioConfig", "RunSpec"],
    )

    def load_data(spec):
        seen["primary_spec"] = spec
        return primary

    def load_timeframe_sources(spec):
        seen["source_spec"] = spec
        seen["source_calls"] = int(seen.get("source_calls", 0)) + 1
        return {"1d": daily}

    def make_build_fn(pc, *, param_targets=None):
        def build(config):
            return candidate_build(
                strategies=["candidate"],
                options={
                    **dict(pc.engine_options),
                    "library": dict(pc.library),
                    "candidate_marker": (config or {}).get("slippage_bps"),
                },
                executed_run_identity="descriptor-bound-identity",
                sample_descriptor={"role": "test"},
            )

        return build

    def walk_forward_optimize(build, frame, param_space, **kwargs):
        seen["primary_frame"] = frame
        seen["candidates"] = [build({"slippage_bps": value}) for value in (0.0, 1.0)]
        return SimpleNamespace()

    fake_research = SimpleNamespace(
        make_build_fn=make_build_fn,
        walk_forward_optimize=walk_forward_optimize,
    )
    fake_adapter = SimpleNamespace(
        PortfolioConfig=real_adapter.PortfolioConfig,
        RunSpec=real_adapter.RunSpec,
        load_data=load_data,
        load_timeframe_sources=load_timeframe_sources,
    )
    monkeypatch.setattr(wf_module, "import_research", lambda: fake_research)
    monkeypatch.setattr(wf_module, "_import_adapter", lambda: fake_adapter)
    monkeypatch.setattr(wf_module, "_resolve_objective", lambda objective: objective)
    monkeypatch.setattr(wf_module, "_serialize_wfo", lambda result: {"status": "ok"})

    original_descriptor = descriptor.copy()
    result = _service(tmp_path).run_walk_forward_optimize_sync(
        saved_config,
        {"slippage_bps": [0.0, 1.0]},
        objective="Sharpe",
        n_windows=2,
    )

    assert result == {"status": "ok"}
    assert seen["source_calls"] == 1
    assert seen["primary_frame"] is primary
    assert seen["source_spec"].engine_options["tf_data"]["1d"] == original_descriptor

    candidates = seen["candidates"]
    assert len(candidates) == 2
    assert candidates[0].options is not candidates[1].options
    assert candidates[0].options["tf_data"] is candidates[1].options["tf_data"]
    assert candidates[0].options["tf_data"]["1d"] is daily
    assert candidates[0].options["library"] == {"DailyClose": "C[1]"}
    assert candidates[0].executed_run_identity == "descriptor-bound-identity"
    assert saved_config["engine_options"]["tf_data"]["1d"] == original_descriptor
    assert not isinstance(saved_config["engine_options"]["tf_data"]["1d"], pd.DataFrame)


def test_true_wfo_without_managed_sources_keeps_builder_unchanged(tmp_path, monkeypatch):
    """The ordinary path does not require the managed-source adapter method."""
    seen = {}
    real_adapter = __import__(
        "photontest.app_services.adapters.photontest_adapter",
        fromlist=["PortfolioConfig", "RunSpec"],
    )

    def make_build_fn(pc, *, param_targets=None):
        def build(config):
            seen["build"] = True
            return ["candidate"], {"shared_cash": True}

        return build

    def walk_forward_optimize(build, frame, param_space, **kwargs):
        seen["candidate"] = build({})
        return SimpleNamespace()

    fake_research = SimpleNamespace(
        make_build_fn=make_build_fn,
        walk_forward_optimize=walk_forward_optimize,
    )
    fake_adapter = SimpleNamespace(
        PortfolioConfig=real_adapter.PortfolioConfig,
        RunSpec=real_adapter.RunSpec,
        load_data=lambda spec: _frame("1d"),
    )
    monkeypatch.setattr(wf_module, "import_research", lambda: fake_research)
    monkeypatch.setattr(wf_module, "_import_adapter", lambda: fake_adapter)
    monkeypatch.setattr(wf_module, "_resolve_objective", lambda objective: objective)
    monkeypatch.setattr(wf_module, "_serialize_wfo", lambda result: {"status": "ok"})

    service = _service(tmp_path)
    result = service.run_walk_forward_optimize_sync(
        {
            "name": "OrdinaryWFO",
            "data_source": "fine.csv",
            "start_date": "2025-01-01",
            "end_date": "2025-01-07",
            "initial_capital": 100_000,
            "engine_options": {},
            "strategies": [{"name": "s", "entry_setup": "False", "exit_rule": "False"}],
        },
        {"slippage_bps": [0.0]},
        objective="Sharpe",
        n_windows=2,
    )

    assert result == {"status": "ok"}
    assert seen["build"] is True
    assert seen["candidate"] == (["candidate"], {"shared_cash": True})
