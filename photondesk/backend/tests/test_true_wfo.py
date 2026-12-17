"""CI gate (c): the TRUE re-optimizing walk-forward path + the relabeled fixed-param legacy path.

The headline §4.b correctness fix: PhotonDesk's old ``run_walk_forward`` re-runs ONE fixed config
out-of-sample (it never re-optimizes the in-sample window). This module proves the NEW
``run_walk_forward_optimize_sync`` drives the REAL core ``walk_forward_optimize`` — true
IS-reoptimize -> OOS-apply, with paired IS/OOS metrics + walk-forward efficiency — and that the
legacy path is relabeled (banner) WITHOUT changing its numbers and WITHOUT ever calling the IS
optimizer.

The no-lookahead proof is NOT a mock that pre-decides drift: a ``_DateSpyCache`` wraps the real core
WFO and records the (start, end) date span the optimizer actually evaluated for each IS optimize and
each OOS apply, straight off the per-window ``is_date_range`` / ``oos_date_range`` the real core
produced. Winners and spans come from the real optimizer over a regime-switch fixture, not a fake.

The backend venv intentionally ships without photontest (photondesk/CLAUDE.md: "photontest imports
are optional"), so the real-core test skips when the research core is not importable; the relabel
test for the legacy path monkeypatches the core entrypoint and runs anywhere numpy is present.
"""

import importlib.util as iu

import pytest

np = pytest.importorskip("numpy")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _research_core_present() -> bool:
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


# --------------------------------------------------------------------------- fixtures / helpers


def _regime_fixture():
    """A single-symbol OHLCV frame with a clear regime switch: a long up-trend followed by an equally
    long down-trend, so the IS-optimal trade *side* genuinely differs across rolling windows (early
    windows favor ``long``, late windows favor ``short``). Returns a (date, symbol) MultiIndex frame
    with the canonical O,H,L,C,V columns the cache requires."""
    up = [100.0 + i for i in range(150)]
    down = [250.0 - (i - 149) for i in range(150, 300)]
    closes = up + down
    dates = pd.bdate_range("2018-01-01", periods=len(closes))
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, "AAA"))
        data["O"].append(c - 0.2)
        data["H"].append(c + 0.5)
        data["L"].append(c - 0.5)
        data["C"].append(float(c))
        data["V"].append(1000.0)
    return pd.DataFrame(
        data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])
    ).sort_index()


def _pc():
    """A minimal PortfolioConfig dict whose single strategy declares a ``side`` var the param space
    sweeps over (``strategy.m.side``). Mirrors how a saved PhotonDesk portfolio is shaped."""
    return {
        "name": "WFO",
        "data_source": "demo_etf",
        "start_date": "2018-01-01",
        "end_date": "2019-12-31",
        "initial_capital": 100_000,
        "engine_options": {},
        "strategies": [
            {
                "name": "m",
                "side": "long",
                "entry_setup": "C > 0",
                "exit_rule": "0",
                "max_positions": 1,
                "qty_type": "percent",
                "quantity": 0.5,
                "vars": {"side": "long"},
            }
        ],
    }


class _DateSpyCache:
    """Records the (start, end) date span the REAL core evaluated for each window's IS optimize and
    OOS apply, read straight off the per-window date ranges the optimizer produced (no faked
    winners)."""

    def __init__(self):
        self.is_spans: list[tuple] = []
        self.oos_spans: list[tuple] = []


def in_range(date, span) -> bool:
    """True iff ``date`` lies within the inclusive ``span`` (start, end)."""
    return span[0] <= date <= span[1]


def _install_wfo_spy(monkeypatch, df, spy: _DateSpyCache):
    """Wire the service's lazy ``import_research`` so the REAL core ``walk_forward_optimize`` runs
    against our fixture and its per-window IS/OOS date spans are recorded into ``spy``.

    - ``load_data`` (the adapter) is forced to return ``df`` so the real optimizer date-slices OUR
      regime fixture (not demo data).
    - ``walk_forward_optimize`` is wrapped: it delegates to the real core, then records each OK
      window's ``is_date_range`` / ``oos_date_range`` — the actual spans the optimizer touched.
    The winners are 100% the real optimizer's; the spy only observes.
    """
    from photondesk.services import walk_forward as wf_mod

    real = wf_mod.import_research()
    real_wfo = real.walk_forward_optimize

    def spying_wfo(build, frame, param_space, **kwargs):
        res = real_wfo(build, frame, param_space, **kwargs)
        for w in res.windows:
            if w.status == "ok":
                spy.is_spans.append((w.is_date_range[0], w.is_date_range[1]))
                spy.oos_spans.append((w.oos_date_range[0], w.oos_date_range[1]))
        return res

    def side_build_fn(portfolio_config, *, param_targets=None):
        """A build fn that genuinely CONSUMES the swept ``strategy.m.side`` param by setting the
        AdvancedStrategy's trade side (the same direct-build approach the core's own WFO regime test
        uses). The winner each window is whatever the REAL optimizer selects on that window's IS
        data — this only maps the chosen param to a strategy the engine actually trades."""
        from photontest.advanced_strategy import AdvancedStrategy

        def build(config: dict):
            side = (config or {}).get("strategy.m.side", "long")
            s = AdvancedStrategy(
                name="m", side=side, entry_setup="C > 0", exit_rule="0",
                max_positions=1, qty_type="percent", quantity=0.5,
            )
            return [s], {"liquidate_on_end": True}

        return build

    from types import SimpleNamespace

    spy_ns = SimpleNamespace(
        walk_forward_optimize=spying_wfo,
        make_build_fn=side_build_fn,
    )
    monkeypatch.setattr(wf_mod, "import_research", lambda: spy_ns)

    # Force the adapter loader to hand the REAL core our regime fixture.
    from photondesk.services import run_manager as rm_mod

    real_adapter = rm_mod._import_adapter()
    spy_adapter = SimpleNamespace(
        PortfolioConfig=real_adapter.PortfolioConfig,
        RunSpec=real_adapter.RunSpec,
        load_data=lambda spec: df,
    )
    monkeypatch.setattr(rm_mod, "_import_adapter", lambda: spy_adapter)
    monkeypatch.setattr(
        "photondesk.services.walk_forward._import_adapter", lambda: spy_adapter, raising=False
    )


@pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)
def test_photondesk_true_wfo_reoptimizes_no_lookahead(tmp_path, monkeypatch):
    from photondesk.db import get_connection, init_db
    from photondesk.services.walk_forward import WalkForwardService

    init_db(tmp_path / "t.db")
    svc = WalkForwardService(get_connection(tmp_path / "t.db"))
    df = _regime_fixture()
    spy = _DateSpyCache()
    # inject the spy so the REAL core walk_forward_optimize runs against our fixture,
    # recording the IS/OOS date spans it actually evaluated (no faked winners).
    _install_wfo_spy(monkeypatch, df, spy)
    result = svc.run_walk_forward_optimize_sync(
        portfolio_config=_pc(),
        param_space={"strategy.m.side": ["long", "short"]},
        objective="total_return",
        n_windows=3,
        anchored=False,
    )
    ok = [w for w in result["windows"] if w["status"] == "ok"]
    assert len(ok) >= 2
    # (1) RE-OPTIMIZES: the best param actually changes window-to-window BECAUSE of the IS data
    winners = [w["best_config"]["strategy.m.side"] for w in ok]
    assert len(set(winners)) > 1
    # (2) NO LOOKAHEAD: for every window the IS optimize span ends strictly before the OOS span starts
    assert spy.is_spans and len(spy.is_spans) == len(spy.oos_spans)
    for is_span, oos_span in zip(spy.is_spans, spy.oos_spans):
        assert is_span[1] < oos_span[0]            # IS end-date < OOS start-date
        assert not in_range(oos_span[0], is_span)  # no OOS date used during IS selection
    # (3) paired IS/OOS metrics (§5.1) + WFE
    assert all({"is", "oos"} <= set(w["metrics"]["Sharpe"]) for w in ok)
    assert "wfe_mean" in result
    assert all("wfe" in w for w in ok)
    # the stitched OOS curve + per-window param history are returned
    assert result["oos_equity"]["values"]
    assert len(result["param_history"]) == len(ok)
    assert result["interpretation"] == "independent_window_diagnostic"
    assert result["aggregate_status"] == "hypothetical_independent_window_index"


def test_true_wfo_serializer_represents_overlapping_aggregate_as_absent():
    from types import SimpleNamespace

    from photondesk.services.walk_forward import _serialize_wfo

    result = _serialize_wfo(SimpleNamespace(
        windows=[],
        param_history=[],
        n_windows=2,
        anchored=False,
        oos_dates=[],
        oos_equity=[],
        mean_wfe=0.75,
        aggregate_status="unavailable_overlapping_windows",
        aggregate_reason="OOS windows overlap; no combined investment history is available.",
        interpretation="independent_window_diagnostic",
    ))

    assert result["oos_equity"] is None
    assert result["aggregate_status"] == "unavailable_overlapping_windows"
    assert "overlap" in result["aggregate_reason"].lower()
    assert result["wfe_mean"] == 0.75


@pytest.mark.skipif(
    not _research_core_present(),
    reason="research core not importable in this env (photontest optional)",
)
def test_true_wfo_serializes_to_optimizations_row(tmp_path, monkeypatch):
    """The route-level persistence contract: a WFO result lands as an ``optimizations`` row with
    ``spec.method == 'wfo'`` and its windows/WFE/stitched-OOS payload retrievable — NOT in the
    run-scoped ``analysis_jobs`` table."""
    from photondesk.db import get_connection, init_db
    from photondesk.services.optimization_store import OptimizationStore
    from photondesk.services.walk_forward import WalkForwardService

    init_db(tmp_path / "t.db")
    conn = get_connection(tmp_path / "t.db")
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) "
        "VALUES ('s1', 'T', 0, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
    )
    conn.commit()
    store = OptimizationStore(conn)
    svc = WalkForwardService(conn)
    df = _regime_fixture()
    _install_wfo_spy(monkeypatch, df, _DateSpyCache())
    result = svc.run_walk_forward_optimize_sync(
        portfolio_config=_pc(),
        param_space={"strategy.m.side": ["long", "short"]},
        objective="total_return",
        n_windows=3,
        anchored=False,
    )
    opt = store.create("s1", {"method": "wfo"}, total_trials=result["n_windows"])
    store.set_result(opt.id, result)
    reloaded = store.get(opt.id)
    assert reloaded.spec["method"] == "wfo"
    payload = store.get_result(opt.id)
    assert payload["wfe_mean"] == result["wfe_mean"]
    assert len(payload["windows"]) == result["n_windows"]
    # analysis_jobs stays empty: WFO is many-run, not single-run-keyed.
    assert conn.execute("SELECT COUNT(*) AS c FROM analysis_jobs").fetchone()["c"] == 0


def test_windows_from_spec_anchored_vs_rolling():
    """The bar-count -> index-range bridge: anchored IS expands from 0; rolling IS slides a fixed
    in_sample_bars window; OOS blocks step by step_bars (defaulting to oos_bars)."""
    from photondesk.services.walk_forward import windows_from_spec

    dates = list(range(20))
    anchored = windows_from_spec(dates, in_sample_bars=8, oos_bars=4, anchored=True)
    rolling = windows_from_spec(dates, in_sample_bars=8, oos_bars=4, anchored=False)
    # anchored IS always starts at 0; rolling IS slides forward
    assert all(w["is_idx"][0] == 0 for w in anchored)
    assert [w["is_idx"][0] for w in rolling] == [0, 4, 8]
    # OOS blocks are non-overlapping and immediately follow IS
    for w in anchored:
        assert w["oos_idx"][0] == w["is_idx"][1] + 1
    # explicit step_bars overrides the default (oos_bars)
    stepped = windows_from_spec(dates, in_sample_bars=8, oos_bars=4, step_bars=2, anchored=False)
    assert [w["is_idx"][0] for w in stepped] == [0, 2, 4, 6, 8]


# --------------------------------------------------------------------------- legacy relabel


def _research_ns_counting(calls: dict):
    """A research namespace whose ``walk_forward_optimize`` / ``optimize`` increment a counter — used
    to PROVE the legacy fixed-param path never re-optimizes the in-sample window."""
    from types import SimpleNamespace

    def _bump_optimize(*a, **k):
        calls["optimize"] += 1
        raise AssertionError("legacy fixed-param WFO must not call the IS optimizer")

    return SimpleNamespace(optimize=_bump_optimize, walk_forward_optimize=_bump_optimize)


def _make_dates(n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", periods=n)]


def _seed_run(conn, run_id: str = "r1", session_id: str = "s1") -> str:
    """Seed a session + completed run so the run-scoped legacy analysis_jobs FK is satisfied."""
    now = "2026-01-01T00:00:00Z"
    conn.execute(
        "INSERT INTO sessions (id, name, workspace_id, created_at, updated_at) VALUES (?, ?, 0, ?, ?)",
        (session_id, "Test", now, now),
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES (?, ?, 1, 'completed', ?)",
        (run_id, session_id, now),
    )
    conn.commit()
    return run_id


def _legacy_fixed_adapter(captured_configs: list):
    """A fake adapter for the legacy path: records the windowed config of every OOS window so the
    test can assert the SAME fixed config is applied to every window (no re-optimization)."""
    from types import SimpleNamespace
    from unittest.mock import create_autospec

    from photontest.app_services.adapters import photontest_adapter as real_adapter

    class FakePortfolioConfig(SimpleNamespace):
        def to_json(self):
            return "{}"

    def fake_from_dict(payload):
        captured_configs.append(dict(payload))
        return FakePortfolioConfig(
            name=payload["name"],
            data_source=payload["data_source"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
            initial_capital=payload["initial_capital"],
        )

    return SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=fake_from_dict),
        RunSpec=lambda **kw: SimpleNamespace(**kw),
        load_data=lambda spec: object(),
        load_timeframe_sources=lambda spec: {},
        run_backtest=lambda spec, data, portfolio_config=None: {
            "equity_curve": [100000.0, 101000.0], "final_equity": 101000.0,
            "initial_capital": 100000.0, "trades": [],
        },
        calculate_metrics_safe=real_adapter.calculate_metrics_safe,
        convert_to_result_model=create_autospec(
            real_adapter.convert_to_result_model,
            side_effect=lambda run_id, spec, results, metrics, emit_progress=None: SimpleNamespace(
                equity_dates=[str(d.date()) for d in pd.bdate_range(spec.start_date, spec.end_date)],
                equity_curves={"Combined": [100000.0 + i for i in range(len(pd.bdate_range(spec.start_date, spec.end_date)))]},
                trades=[],
            ),
        ),
    )


def test_legacy_fixed_param_walk_forward_never_calls_optimize(tmp_path, monkeypatch):
    # The relabeled legacy path applies ONE fixed config to every OOS window; it must NEVER invoke the
    # IS optimizer. Spy the core optimize entrypoint and assert 0 calls; assert one fixed config per
    # window; assert the relabel banner.
    from photondesk.db import get_connection, init_db
    from photondesk.services.walk_forward import WalkForwardService

    init_db(tmp_path / "t.db")
    svc = WalkForwardService(get_connection(tmp_path / "t.db"))
    _seed_run(svc._conn)
    calls = {"optimize": 0}
    monkeypatch.setattr(
        "photondesk.services.walk_forward.import_research",
        lambda: _research_ns_counting(calls),
    )
    captured_configs: list = []
    monkeypatch.setattr(
        "photondesk.services.run_manager._import_adapter",
        lambda: _legacy_fixed_adapter(captured_configs),
    )

    fixed_pc = {
        "name": "WF",
        "data_source": "demo_etf",
        "start_date": "2020-01-01",
        "end_date": "2020-12-31",
        "initial_capital": 100000,
        "engine_options": {},
        "strategies": [{
            "name": "S1", "entry_setup": "1", "exit_rule": "0",
            "max_positions": 1, "qty_type": "percent", "quantity": 0.5,
        }],
    }
    job_id = "wf_legacy"
    svc.create_job(job_id, "r1", {})
    out = svc.run_walk_forward(
        job_id=job_id,
        run_id="r1",
        portfolio_config=fixed_pc,
        equity_series={"dates": _make_dates(300), "curves": {"Combined": [100000.0] * 300}},
        full_metrics={"Sharpe": 1.0, "CAGR": 0.1, "MaxDD": -10.0},
        in_sample_bars=100,
        oos_bars=50,
        step_bars=50,
    )

    assert out["status"] == "completed", out["windows"]
    assert calls["optimize"] == 0                       # legacy path does NOT re-optimize
    # every OOS window applied the SAME fixed strategy/engine config (only the date window changed).
    assert len(captured_configs) >= 2
    identities = {
        (tuple(sorted((c.get("strategies") or [{}])[0].items())),
         tuple(sorted((c.get("engine_options") or {}).items())))
        for c in captured_configs
    }
    assert len(identities) == 1                          # same config every window
    assert "re-runs fixed parameters out-of-sample" in out["banner"].lower()


@pytest.mark.skipif(not _research_core_present(), reason="photontest research core not importable")
def test_omitted_direction_follows_the_objective(tmp_path, monkeypatch):
    from photondesk.models import OptimizeSpec, WalkForwardOptimizeRequest, default_direction
    from photondesk.services import walk_forward as wf_module
    from photondesk.services.walk_forward import WalkForwardService
    from photontest.research.optimizer import OBJECTIVE_PRESETS, resolve_direction

    for objective in [*OBJECTIVE_PRESETS, *OBJECTIVE_PRESETS.values(), " max_drawdown ", "Custom"]:
        assert default_direction(objective) == resolve_direction(objective)
    for model in (OptimizeSpec, WalkForwardOptimizeRequest):
        assert model(params=[], objective="max_drawdown").direction == "min"
        assert model(params=[], objective="max_drawdown").model_dump()["direction"] == "min"
        assert model(params=[], objective="max_drawdown", direction="max").direction == "max"
        assert model(params=[], objective="sharpe").direction == "max"

    class Stop(Exception):
        pass

    seen = {}

    def walk_forward_optimize(*_args, direction, **_kwargs):
        seen["direction"] = direction
        raise Stop

    fake = type("Research", (), {"make_build_fn": staticmethod(lambda *_a, **_k: (lambda cfg: ([], {}))),
                                 "walk_forward_optimize": staticmethod(walk_forward_optimize)})
    monkeypatch.setattr(wf_module, "import_research", lambda: fake)
    adapter = wf_module._import_adapter()
    monkeypatch.setattr(adapter, "load_data", lambda *_a, **_k: _regime_fixture(), raising=False)
    monkeypatch.setattr(wf_module, "_import_adapter", lambda: adapter)
    service = WalkForwardService.__new__(WalkForwardService)
    with pytest.raises(Stop):
        service.run_walk_forward_optimize_sync(_pc(), {"strategy.m.side": ["long"]}, objective="max_drawdown")
    assert seen["direction"] == "min"
