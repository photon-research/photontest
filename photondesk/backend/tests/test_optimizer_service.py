"""Tests for OptimizationService — the core-driven, parallel, persisted optimizer.

The orchestration tests fake ONLY the optimizer's engine evaluation (they hand the service a
canned OptimizeResult whose trials carry per-trial captured returns), but route the overfitting
gate through the REAL pure core ``overfitting_gate_result`` + serializer — so the gate is genuinely
exercised (calibrated on noise vs a persistent signal), not asserted non-null against a mock.

The backend venv intentionally ships without photontest (photondesk/CLAUDE.md: "photontest imports
are optional"), so these tests skip when the research core is not importable — the real end-to-end
path is only assertable where the core (and its demo data) is actually present.
"""

import asyncio
import importlib.util as iu
import threading
from types import SimpleNamespace

import pytest

# numpy ships with the research env but not the bare backend venv (photontest optional); skip the
# whole module cleanly at collection rather than erroring when it (and the core below) are absent.
np = pytest.importorskip("numpy")

from photondesk.db import get_connection, init_db
from photondesk.services.run_store import RunStore
from photondesk.services.run_manager import RunManager
from photondesk.services.optimization_store import OptimizationStore
from photondesk.services.optimizer_service import (
    OptimizationService,
    build_param_space,
    subscribe_optimization,
    unsubscribe_optimization,
)
from photondesk.services.experiment_store import ExperimentStore
from photondesk.models import OptimizeSpec, OptimizeParam, SweepParamRange


def _research_core_present() -> bool:
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


# The orchestration tests drive the REAL pure gate + the REAL core dataclasses, so they only run
# where the research core is importable. build_param_space is pure-Python (no engine) but routes via
# parse_param_target, which lives in the core — so it too needs the core present.
pytestmark = pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)


# --------------------------------------------------------------------------- helpers


def _seed_session(run_store: RunStore, session_id: str = "sess1") -> str:
    run_store._conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, "Test", 0, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    )
    run_store._conn.commit()
    return session_id


def _base_config() -> dict:
    return {
        "name": "TestPortfolio",
        "description": "",
        "strategies": [
            {
                "name": "RSI2",
                "side": "long",
                "entry_setup": "RSI(2) < 15",
                "exit_rule": "RSI(2) > 50",
                "setup_score": None,
                "max_positions": 5,
                "qty_type": "percent",
                "quantity": 0.2,
                "slippage": None,
                "indicators": [],
            }
        ],
        "initial_capital": 100000,
        "data_source": "demo_etf",
        "start_date": "2020-01-01",
        "end_date": "2024-01-01",
        "engine_options": {},
    }


@pytest.mark.asyncio
async def test_real_core_optimization_persists_trials_and_experiment(tmp_path, monkeypatch):
    """Exercise the production boundary that unit fakes cannot cover.

    Real trials must carry canonical run receipts into the strict experiment
    lineage store. Unit fakes do not cross that post-trial persistence boundary.
    """
    # Exercise the journal in a deliberately dirty development checkout without
    # weakening the production rule that an environment label cannot mask dirty
    # source. Identity resolution itself has direct contract tests in
    # tests/test_optimizer_resume_core.py.
    monkeypatch.setattr(
        "photontest.research.optimization_identity.resolve_implementation_identity",
        lambda: ("git:test-core:tree:test-core", False),
    )
    db = tmp_path / "real-core.db"
    init_db(db)
    run_conn = get_connection(db)
    opt_conn = get_connection(db)
    experiment_conn = get_connection(db)
    run_store = RunStore(run_conn)
    opt_store = OptimizationStore(opt_conn)
    experiment_store = ExperimentStore(experiment_conn)
    session_id = _seed_session(run_store)
    service = OptimizationService(
        opt_store,
        run_store,
        RunManager(run_store),
        max_workers=1,
        experiment_store=experiment_store,
    )
    spec = OptimizeSpec(
        params=[OptimizeParam(path="engine.slippage_bps", values=[0, 10])],
        objective="sharpe",
        direction="max",
        method="grid",
        overfit_gate=False,
        seed=7,
        n_workers=1,
        max_trials=2,
    )
    created = service.create(session_id, _base_config(), spec)
    events = subscribe_optimization(created.id)
    try:
        await service.execute(created.id, session_id, _base_config(), spec)
        emitted = []
        while not events.empty():
            emitted.append(events.get_nowait())
        completed = opt_store.get(created.id)
        trial_runs = run_store.list_runs_for_optimization(created.id)
        leaderboard = experiment_store.all()
        journal = opt_store.optimization_journal()
        journal_status = journal.status(created.id)
        journal_trial_ids = [trial.trial_id for trial in journal.load_trials(created.id)]
    finally:
        unsubscribe_optimization(created.id, events)
        run_conn.close()
        opt_conn.close()
        experiment_conn.close()

    error_events = [event for event in emitted if event.get("error")]
    assert completed is not None
    assert completed.status == "completed", error_events
    assert completed.completed_trials == 2
    assert len(completed.trial_summaries) == 2
    assert completed.best_run_id is not None
    assert len(trial_runs) == 2
    assert {run.optimization_trial_id for run in trial_runs} == {0, 1}
    assert journal_status == "completed"
    assert journal_trial_ids == [0, 1]
    assert all(run.receipt["strategy"]["source_sha256"] for run in trial_runs)
    assert len(leaderboard) == 1
    assert len(leaderboard[0]["trial_runs"]) == 2


# Number of trial columns for the gate fixtures. PBO's CSCV split is only statistically meaningful
# with enough configs — at N=3 it is seed-noise (range ~0.04..0.63 across seeds), so the gate's
# calibrated band only holds once there are ~20 columns to rank in vs out of sample.
_GATE_TRIALS = 20


def _fake_optimize_only(returns_matrix):
    """Fake ONLY optimize(): return an OptimizeResult-shaped object whose trials carry the supplied
    per-trial returns columns. The gate is NOT faked — the real pure core overfitting_gate_result()
    consumes these captured returns (no caller-side matrix building). One trial per matrix column."""
    from photontest.research.optimizer import OptimizeResult, Trial  # real dataclasses

    n = returns_matrix.shape[1]
    trials = [
        Trial(i, {"engine.max_positions": i}, float(np.mean(returns_matrix[:, i])),
              {"Sharpe": 1.0, "Sharpe_is": 1.0, "Sharpe_oos": 1.0}, "ok")
        for i in range(n)
    ]
    best = max(trials, key=lambda t: t.objective)
    res = OptimizeResult(best=best, trials=trials, n_trials=len(trials),
                         direction="max", method="grid", seed=0)
    # attach captured returns the way the core does (per the capture_returns contract)
    for t, col in zip(trials, returns_matrix.T):
        t.returns = col
    return res


def _research_ns(optimize_result):
    """A SimpleNamespace whose .optimize(...) returns the supplied result and whose other members
    are the REAL core callables (make_build_fn / validate_param_space / serializers)."""
    import photontest.research.portfolio_adapter as pa

    def _optimize(*args, **kwargs):
        return optimize_result

    return SimpleNamespace(
        optimize=_optimize,
        make_build_fn=pa.make_build_fn,
        validate_param_space=pa.validate_param_space,
        serialize_optimize_result=pa.serialize_optimize_result,
        serialize_wfo_result=pa.serialize_wfo_result,
    )


def _dummy_trial_with_is_oos():
    """A Trial carrying paired IS/OOS metrics the way the engine emits them (suffixed keys)."""
    from photontest.research.optimizer import Trial

    return Trial(
        0,
        {"engine.max_positions": 5},
        1.2,
        {"Sharpe_is": 1.2, "Sharpe_oos": 0.9},
        "ok",
    )


def _ok_gate():
    """A robust OverfitGateResult so the honest-N spy test doesn't depend on a real computation."""
    from photontest.research.overfitting_gate import OverfitGateResult

    return OverfitGateResult(
        dsr=0.95, psr=0.95, pbo=0.05, pbo_detail={}, reality_check_p=0.01, spa_p=0.01,
        n_trials=137, verdict="robust", scope="in_sample_only",
    )


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def svc(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    init_db(db)
    run_store = RunStore(get_connection(db))
    opt_store = OptimizationStore(get_connection(db))
    service = OptimizationService(opt_store, run_store, RunManager(run_store), max_workers=1)
    # These orchestration tests replace import_research().optimize with deterministic in-memory
    # results. Keep that seam explicit and independent of whether the source checkout is clean
    # (which enables the production journal). The real-core test above exercises the journal path.
    monkeypatch.setattr(service, "_build_journal_contract", lambda **_kwargs: None)
    return service, opt_store, run_store


# --------------------------------------------------------------------------- param-space routing


def test_build_param_space_routes_engine_and_strategy():
    spec = OptimizeSpec(params=[
        OptimizeParam(path="engine.max_positions", values=[5, 10]),
        OptimizeParam(path="strategy.trend.lookback", range=SweepParamRange(min=10, max=20, step=10)),
    ])
    ps, targets = build_param_space(spec)
    assert ps["engine.max_positions"] == [5, 10]
    assert ps["strategy.trend.lookback"] == [10, 20]
    assert targets["engine.max_positions"] == "engine_option"
    assert targets["strategy.trend.lookback"] == "strategy_var"


# --------------------------------------------------------------------------- gate orchestration


@pytest.mark.asyncio
async def test_gate_calibrates_on_noise_through_real_serializer(svc, monkeypatch):
    # Pure-noise trials: no trial truly outperforms => PBO must be near 0.5 (overfit-prone).
    service, opt_store, run_store = svc
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, size=(750, _GATE_TRIALS))
    res = _fake_optimize_only(noise)
    monkeypatch.setattr("photondesk.services.optimizer_service.import_research",
                        lambda: _research_ns(res))   # only optimize() is faked
    sess = _seed_session(run_store)
    spec = OptimizeSpec(params=[OptimizeParam(path="engine.max_positions",
                                              values=list(range(_GATE_TRIALS)))],
                        objective="sharpe", overfit_gate=True)
    opt = service.create(sess, _base_config(), spec)
    await service.execute(opt.id, sess, _base_config(), spec)
    got = opt_store.get(opt.id)
    assert got.status == "completed"
    assert len(got.trial_summaries) == _GATE_TRIALS
    assert got.best_run_id is not None
    # REAL gate verdict (serialized): noise => high PBO / non-robust
    assert 0.30 <= got.overfit["pbo"] <= 0.70          # calibrated, not just non-null
    assert got.overfit["verdict"] in ("suspect", "overfit")


@pytest.mark.asyncio
async def test_gate_passes_on_persistent_signal(svc, monkeypatch):
    # One trial has a persistent positive edge => low PBO, robust verdict.
    service, opt_store, run_store = svc
    rng = np.random.default_rng(1)
    cols = rng.normal(0, 0.01, size=(750, _GATE_TRIALS))
    cols[:, 1] += 0.0015   # trial 1 persistently outperforms
    res = _fake_optimize_only(cols)
    monkeypatch.setattr("photondesk.services.optimizer_service.import_research",
                        lambda: _research_ns(res))
    sess = _seed_session(run_store)
    spec = OptimizeSpec(params=[OptimizeParam(path="engine.max_positions",
                                              values=list(range(_GATE_TRIALS)))],
                        objective="sharpe", overfit_gate=True)
    opt = service.create(sess, _base_config(), spec)
    await service.execute(opt.id, sess, _base_config(), spec)
    got = opt_store.get(opt.id)
    assert got.overfit["pbo"] <= 0.20
    assert got.overfit["verdict"] == "robust"


# --------------------------------------------------------------------------- §5.1 IS/OOS summaries


def test_trial_summaries_carry_is_oos_pairs_grouped_by_metric(svc):
    # §5.1 hard rule: every persisted trial summary exposes paired IS/OOS metrics.
    service, opt_store, run_store = svc
    summary = service._trial_summary_for(_dummy_trial_with_is_oos())   # helper under test
    assert summary["metrics"]["Sharpe"] == {
        "full": None, "is": pytest.approx(1.2), "oos": pytest.approx(0.9)
    }


def test_trial_summaries_label_unsuffixed_metrics_as_full_sample(svc):
    # Plain optimize emits full-sample MetricsCalculator output. Preserve it without inventing OOS.
    from photontest.research.optimizer import Trial

    service, _opt_store, _run_store = svc
    summary = service._trial_summary_for(
        Trial(0, {"engine.slippage_bps": 0}, 1.2, {"Sharpe": 1.2, "MAR": 0.7}, "ok")
    )
    assert summary["metrics"]["Sharpe"] == {"full": pytest.approx(1.2), "is": None, "oos": None}
    assert summary["metrics"]["MAR"] == {"full": pytest.approx(0.7), "is": None, "oos": None}


# --------------------------------------------------------------------------- runnable best-run spec


@pytest.mark.asyncio
async def test_best_run_persists_a_runnable_reproducible_spec(svc, monkeypatch):
    # P2.10: each persisted trial run (and the best run) must carry a REAL, reproducible, runnable
    # config — the base portfolio with the trial's swept params APPLIED and the REAL data_source —
    # not a `demo_etf` stub that just records {"params": ...}. The old stub stored
    # {"params": ..., "data_source": "demo_etf"} so the best run could not be re-run from its config.
    service, opt_store, run_store = svc

    from photontest.research.optimizer import OptimizeResult, Trial

    # Two trials with DISTINCT swept values; trial 1 wins (higher objective). One axis is an engine
    # option (engine.max_positions), the other a strategy var (strategy.RSI2.lookback) so the
    # apply-onto-base routing is exercised on BOTH target kinds.
    t0 = Trial(0, {"engine.max_positions": 3, "strategy.RSI2.lookback": 10}, 0.1,
               {"Sharpe": 0.1, "Sharpe_is": 0.1, "Sharpe_oos": 0.1}, "ok")
    t1 = Trial(1, {"engine.max_positions": 7, "strategy.RSI2.lookback": 30}, 0.9,
               {"Sharpe": 0.9, "Sharpe_is": 0.9, "Sharpe_oos": 0.9}, "ok")
    res = OptimizeResult(best=t1, trials=[t0, t1], n_trials=2,
                         direction="max", method="grid", seed=0)
    monkeypatch.setattr("photondesk.services.optimizer_service.import_research",
                        lambda: _research_ns(res))

    base = _base_config()
    base["data_source"] = "yfinance:SPY"   # a REAL, NON-demo_etf data source
    # Its prices are saved already, so the test needs no internet.
    import pandas as pd
    from photontest import data as prices

    days = pd.bdate_range("2015-01-02", pd.Timestamp.now().normalize() - pd.Timedelta(days=1), name="date")
    prices.save_parquet(pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6}, index=days), prices.saved_yahoo_path("SPY"))
    sess = _seed_session(run_store)
    spec = OptimizeSpec(
        params=[
            OptimizeParam(path="engine.max_positions", values=[3, 7]),
            OptimizeParam(path="strategy.RSI2.lookback", values=[10, 30]),
        ],
        objective="sharpe", overfit_gate=False,
    )
    opt = service.create(sess, base, spec)
    await service.execute(opt.id, sess, base, spec)

    got = opt_store.get(opt.id)
    assert got.status == "completed"
    assert got.best_run_id is not None

    best = run_store.get(got.best_run_id)
    cfg = best.portfolio_config or {}

    # 1. REAL data source carried onto the run row + into the config — never a demo_etf stub.
    assert best.data_source == "yfinance:SPY"
    assert cfg.get("data_source") == "yfinance:SPY"

    # 2. The config is the REPRODUCIBLE base portfolio (real strategies, capital, window), not a
    #    bare {"params": ...} stub.
    assert cfg.get("strategies"), "best-run config must carry the real strategies"
    assert cfg.get("initial_capital") == base["initial_capital"]
    assert cfg.get("start_date") == base["start_date"]
    assert cfg.get("end_date") == base["end_date"]

    # 3. The BEST trial's swept params are APPLIED into the config so it actually re-runs that combo:
    #    the engine option onto engine_options, the strategy var onto the named strategy's vars.
    assert cfg["engine_options"].get("max_positions") == 7
    rsi2 = next(s for s in cfg["strategies"] if s.get("name") == "RSI2")
    assert str(rsi2.get("vars", {}).get("lookback")) == "30"

    # 4. Trial runs are explicit config-only result rows until future trial objects carry
    #    full equity/trade payloads.
    assert best.status == "completed"
    assert cfg.get("optimization_result_kind") == "config_only"
    assert cfg.get("optimization_trial_id") == 1
    assert cfg.get("optimization_id") == got.id

    # Finalization is safe to repeat: the unique optimization/trial identity reuses both rows.
    published = []
    monkeypatch.setattr(
        "photondesk.services.optimizer_service._publish_optimization_event",
        lambda *args: published.append(args),
    )
    service._persist_trials(opt.id, sess, base, res, spec)
    assert len(run_store.list_runs_for_optimization(opt.id)) == 2
    assert published == []


# --------------------------------------------------------------------------- honest cross-session N


@pytest.mark.asyncio
async def test_honest_N_uses_durable_registry_count(svc, monkeypatch):
    # The gate's multiple-testing N must be the CROSS-SESSION trial count from the core
    # TrialRegistry (trial_registry.py), not just this run's len(ok). Spy the override.
    service, opt_store, run_store = svc
    seen = {}
    import photontest.research.trial_registry as reg
    monkeypatch.setattr(reg.TrialRegistry, "trial_count", lambda self, key: 137)

    # The service calls the PURE dual-API gate (overfitting_gate_result) on its in-memory
    # OptimizeResult; spy the n_trials_override it threads in, then return a real gate result so
    # serialization/persistence still runs (verdict is irrelevant here — only N is asserted).
    def _spy(res, **kw):
        seen["n"] = kw.get("n_trials_override")
        return _ok_gate()

    monkeypatch.setattr("photondesk.services.optimizer_service.overfitting_gate_result", _spy)
    rng = np.random.default_rng(2)
    res = _fake_optimize_only(rng.normal(0, 0.01, size=(750, _GATE_TRIALS)))
    monkeypatch.setattr("photondesk.services.optimizer_service.import_research",
                        lambda: _research_ns(res))
    sess = _seed_session(run_store)
    spec = OptimizeSpec(params=[OptimizeParam(path="engine.max_positions",
                                              values=list(range(_GATE_TRIALS)))],
                        objective="sharpe", overfit_gate=True)
    opt = service.create(sess, _base_config(), spec)
    await service.execute(opt.id, sess, _base_config(), spec)
    assert seen["n"] == 137   # registry count threaded into the gate, not len(trials)


@pytest.mark.asyncio
async def test_honest_N_downgrade_is_loud_and_marked_session_only(svc, monkeypatch, caplog):
    service, opt_store, run_store = svc

    class BrokenRegistry:
        def record_trials(self, key, config_hashes):
            raise OSError("registry write denied")

    service._trial_registry = BrokenRegistry()
    monkeypatch.setattr(
        "photondesk.services.optimizer_service.overfitting_gate_result",
        lambda result, **kwargs: _ok_gate(),
    )
    rng = np.random.default_rng(3)
    res = _fake_optimize_only(rng.normal(0, 0.01, size=(750, _GATE_TRIALS)))
    monkeypatch.setattr(
        "photondesk.services.optimizer_service.import_research",
        lambda: _research_ns(res),
    )
    sess = _seed_session(run_store, "session_only")
    spec = OptimizeSpec(
        params=[OptimizeParam(path="engine.max_positions", values=list(range(_GATE_TRIALS)))],
        objective="sharpe", overfit_gate=True,
    )
    opt = service.create(sess, _base_config(), spec)
    with caplog.at_level("WARNING", logger="photondesk.services.optimizer_service"):
        await service.execute(opt.id, sess, _base_config(), spec)
    stored = opt_store.get(opt.id)
    assert stored is not None
    assert stored.overfit["n_source"] == "session_only"
    assert "session-only N" in caplog.text


# --------------------------------------------------------------------------- live progress counter


@pytest.mark.asyncio
async def test_trial_completed_event_carries_advancing_completed_count(svc, monkeypatch):
    # P2.7: each trial_completed event must carry the running completed_trials count so the live UI
    # counter advances past 0/N before the terminal event/re-fetch. Without it the WS stream never
    # surfaces an interim completed_trials and the counter is stuck at 0.
    from photondesk.services.optimizer_service import (
        subscribe_optimization, unsubscribe_optimization,
    )

    service, opt_store, run_store = svc
    n = 5
    rng = np.random.default_rng(7)
    res = _fake_optimize_only(rng.normal(0, 0.01, size=(750, n)))
    monkeypatch.setattr("photondesk.services.optimizer_service.import_research",
                        lambda: _research_ns(res))
    sess = _seed_session(run_store)
    spec = OptimizeSpec(params=[OptimizeParam(path="engine.max_positions",
                                              values=list(range(n)))],
                        objective="sharpe", overfit_gate=False)
    opt = service.create(sess, _base_config(), spec)

    q = subscribe_optimization(opt.id)
    try:
        await service.execute(opt.id, sess, _base_config(), spec)
    finally:
        unsubscribe_optimization(opt.id, q)

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    completed = [e for e in events if e["type"] == "trial_completed"]
    assert len(completed) == n
    # every trial_completed carries the running completed_trials count, advancing 1..n in order
    counts = [e["completed_trials"] for e in completed]
    assert counts == list(range(1, n + 1))


@pytest.mark.asyncio
async def test_real_trial_progress_precedes_persistence_and_is_not_duplicated(svc, monkeypatch):
    service, opt_store, run_store = svc
    from photontest.research.optimizer import OptimizeResult, Trial
    import photontest.research.portfolio_adapter as portfolio_adapter

    trials = [
        Trial(0, {"engine.max_positions": 2}, 1.0, {"Sharpe": 1.0}, "ok"),
        Trial(1, {"engine.max_positions": 3}, 1.1, {"Sharpe": 1.1}, "ok"),
    ]
    result = OptimizeResult(
        best=trials[1], trials=trials, n_trials=2, direction="max", method="grid", seed=0,
    )
    release_second = threading.Event()

    def controlled_optimize(*args, **kwargs):
        callback = kwargs["on_trial_complete"]
        callback(trials[0])
        assert release_second.wait(5)
        callback(trials[1])
        return result

    monkeypatch.setattr(
        "photondesk.services.optimizer_service.import_research",
        lambda: SimpleNamespace(
            optimize=controlled_optimize,
            make_build_fn=portfolio_adapter.make_build_fn,
            validate_param_space=portfolio_adapter.validate_param_space,
            serialize_optimize_result=portfolio_adapter.serialize_optimize_result,
            serialize_wfo_result=portfolio_adapter.serialize_wfo_result,
        ),
    )
    session_id = _seed_session(run_store)
    spec = OptimizeSpec(
        params=[OptimizeParam(path="engine.max_positions", values=[2, 3])],
        objective="sharpe",
        overfit_gate=False,
    )
    optimization = service.create(session_id, _base_config(), spec)
    queue = subscribe_optimization(optimization.id)
    task = asyncio.create_task(
        service.execute(optimization.id, session_id, _base_config(), spec),
    )
    events = []
    try:
        while True:
            event = await asyncio.wait_for(queue.get(), timeout=10)
            events.append(event)
            if event["type"] == "trial_completed":
                break
        assert event["trial_id"] == 0
        assert event["completed_trials"] == 1
        assert task.done() is False
        assert opt_store.get(optimization.id).completed_trials == 0
    finally:
        release_second.set()

    await asyncio.wait_for(task, timeout=10)
    while not queue.empty():
        events.append(queue.get_nowait())
    unsubscribe_optimization(optimization.id, queue)

    progress = [event for event in events if event["type"] == "trial_completed"]
    assert [event["trial_id"] for event in progress] == [0, 1]
    assert [event["completed_trials"] for event in progress] == [1, 2]
    assert opt_store.get(optimization.id).completed_trials == 2


# --------------------------------------------------------------------------- R1.7 objective keys


def test_ui_objectives_resolve_to_real_metric_keys():
    # R1.7: every objective the optimizer UI offers must resolve to a REAL MetricsCalculator key,
    # not a dead `None` (the old `cagr_oos` / `max_dd_oos` / `sharpe_is` looked plausible but
    # `metrics.get(key)` returned None for them, so a run under them produced no best trial).
    metrics = {"Sharpe": 1.5, "MAR": 0.8, "MaxDD": 12.3, "ROR": 9.1}
    port: dict = {}
    for objective in ("sharpe", "car_mdd", "cagr", "max_drawdown"):
        fn = OptimizationService._resolve_objective(objective)
        assert fn(metrics, port) is not None, f"{objective!r} resolved to a dead None key"
    assert OptimizationService._resolve_objective("sharpe_is")(metrics, port) is None


def test_ordinary_service_rejects_oos_objective_before_persistence(svc):
    service, opt_store, run_store = svc
    session_id = _seed_session(run_store)
    spec = OptimizeSpec(
        params=[OptimizeParam(path="engine.max_positions", values=[2])],
        objective="sharpe",
    )
    # Constructing a legacy/raw spec bypasses Pydantic only to exercise the
    # service's persistence boundary independently of the API schema.
    spec.__dict__["objective"] = "sharpe_oos"

    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        service.create(session_id, _base_config(), spec)

    assert opt_store.list_for_session(session_id) == []


def test_ordinary_api_schema_rejects_oos_objective() -> None:
    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        OptimizeSpec(
            params=[OptimizeParam(path="engine.max_positions", values=[2])],
            objective="sharpe_oos",
        )


def test_holdout_start_in_a_desk_portfolio_is_refused_not_silently_dropped():
    # The Desk cannot seal a holdout yet; it must refuse instead of evaluating the full range.
    from photondesk.services.walk_forward import WalkForwardService

    config = {"name": "p", "strategies": [], "data_source": "demo_etf", "holdout_start": "2023-01-01"}
    spec = OptimizeSpec(params=[OptimizeParam(path="engine.slippage_bps", values=[0])],
                        objective="sharpe", method="grid")
    with pytest.raises(ValueError, match="holdout_start"):
        OptimizationService.__new__(OptimizationService)._run_core(
            dict(config), {"engine.slippage_bps": [0]}, {}, spec)
    with pytest.raises(ValueError, match="holdout_start"):
        WalkForwardService.__new__(WalkForwardService).run_walk_forward_optimize_sync(
            dict(config), {"engine.slippage_bps": [0]}, objective="sharpe")
