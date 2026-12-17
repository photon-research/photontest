"""R1.2b: the PhotonDesk TRUE-WFO surface threads candidate-OOS capture to the research core.

The core ``walk_forward_optimize(capture_candidate_oos=True)`` captures the candidate x period OOS
matrix the overfit gate needs for honest RC/SPA/PBO. Before R1.2b the PhotonDesk request model /
service / route never passed the flag, so a WFO launched from PhotonDesk produced a result whose
gate verdict reported RC/SPA/PBO as unavailable BY CONSTRUCTION.

This covers: ``WalkForwardOptimizeRequest`` exposes ``capture_candidate_oos`` (opt-in, default off),
and ``run_walk_forward_optimize_sync`` forwards it to the core ``walk_forward_optimize`` (on when
requested, off when omitted — never silently on). The core entrypoint is stubbed so the test runs
anywhere numpy is present (the backend venv intentionally ships without photontest)."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
import pandas as pd  # noqa: E402

from photondesk.models import WalkForwardOptimizeRequest


# --------------------------------------------------------------------------- request model

def test_wfo_request_exposes_capture_candidate_oos_default_off():
    f = WalkForwardOptimizeRequest.model_fields["capture_candidate_oos"]
    assert f.default is False, "capture must be opt-in (default off) so the standard path is unchanged"
    req = WalkForwardOptimizeRequest(params=[])
    assert req.capture_candidate_oos is False
    assert WalkForwardOptimizeRequest(params=[], capture_candidate_oos=True).capture_candidate_oos is True


# --------------------------------------------------------------------------- service threads the flag

def _df():
    closes = [100.0 + i for i in range(40)]
    dates = pd.bdate_range("2020-01-01", periods=len(closes))
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, "AAA"))
        data["O"].append(c - 0.2); data["H"].append(c + 0.5)
        data["L"].append(c - 0.5); data["C"].append(float(c)); data["V"].append(1000.0)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


def _pc():
    return {
        "name": "WFO", "data_source": "demo_etf",
        "start_date": "2020-01-01", "end_date": "2020-12-31",
        "initial_capital": 100_000.0, "engine_options": {},
        "strategies": [{
            "name": "m", "side": "long", "entry_setup": "C > 0", "exit_rule": "0",
            "max_positions": 1, "qty_type": "percent", "quantity": 0.5,
        }],
    }


def _install_capture_spy(monkeypatch, df, seen: dict):
    """Stub the lazy research core + adapter so ``run_walk_forward_optimize_sync`` runs with no real
    photontest: record the kwargs the core ``walk_forward_optimize`` is called with."""
    from photondesk.services import walk_forward as wf_mod

    def fake_wfo(build, frame, param_space, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            windows=[], n_windows=0, anchored=True, param_history=[],
            oos_dates=[], oos_equity=[], mean_wfe=None, windows_used=None,
        )

    spy_ns = SimpleNamespace(
        walk_forward_optimize=fake_wfo,
        make_build_fn=lambda pc, *, param_targets=None: (lambda cfg: ([], {})),
    )
    monkeypatch.setattr(wf_mod, "import_research", lambda: spy_ns)

    spy_adapter = SimpleNamespace(
        PortfolioConfig=SimpleNamespace(from_dict=lambda d: SimpleNamespace(
            name=d["name"], data_source=d["data_source"], start_date=d["start_date"],
            end_date=d["end_date"], initial_capital=d["initial_capital"],
        )),
        RunSpec=lambda **kw: SimpleNamespace(**kw),
        load_data=lambda spec: df,
    )
    monkeypatch.setattr(wf_mod, "_import_adapter", lambda: spy_adapter)


def _service(tmp_path):
    from photondesk.db import get_connection, init_db
    init_db(tmp_path / "t.db")
    from photondesk.services.walk_forward import WalkForwardService
    return WalkForwardService(get_connection(tmp_path / "t.db"))


def test_service_rejects_oos_labeled_objective_before_loading_core(tmp_path, monkeypatch):
    from photondesk.services import walk_forward as wf_mod

    svc = _service(tmp_path)
    monkeypatch.setattr(
        wf_mod,
        "import_research",
        lambda: (_ for _ in ()).throw(AssertionError("core must not load")),
    )

    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        svc.run_walk_forward_optimize_sync(
            _pc(),
            {"slippage_bps": [0.0]},
            objective="sharpe_oos",
        )


def test_service_threads_capture_candidate_oos_on(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    seen: dict = {}
    _install_capture_spy(monkeypatch, _df(), seen)
    svc.run_walk_forward_optimize_sync(
        _pc(), {"slippage_bps": [0.0, 50.0]}, objective="Sharpe",
        n_windows=2, warmup_bars=3, capture_candidate_oos=True,
        wfo_id="ordinary-candidate-oos",
    )
    assert seen.get("capture_candidate_oos") is True


def test_service_default_does_not_capture(tmp_path, monkeypatch):
    svc = _service(tmp_path)
    seen: dict = {}
    _install_capture_spy(monkeypatch, _df(), seen)
    svc.run_walk_forward_optimize_sync(
        _pc(), {"slippage_bps": [0.0, 50.0]}, objective="Sharpe",
        n_windows=2, warmup_bars=3,
    )
    assert seen.get("capture_candidate_oos") is False, "capture must be opt-in (default off)"
