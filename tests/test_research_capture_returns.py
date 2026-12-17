"""optimize(capture_returns=True) attaches a per-period return series to each ok trial."""
from __future__ import annotations

import pytest

from photontest.research import optimizer as OPT
from photontest.research.optimizer import optimize


def _patch_engine(monkeypatch, fn):
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fn)


def _result_with_curve(curve):
    return {"equity_curve": list(curve), "final_equity": curve[-1],
            "initial_capital": curve[0], "trades": []}


def test_capture_returns_off_by_default(monkeypatch):
    _patch_engine(monkeypatch, lambda s, c, ic, options=None: _result_with_curve([100.0, 110.0]))
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.1]},
                   objective=lambda m, r: r["final_equity"])
    assert res.trials[0].returns is None


def test_capture_returns_computes_per_period_series(monkeypatch):
    _patch_engine(monkeypatch, lambda s, c, ic, options=None: _result_with_curve([100.0, 110.0, 99.0]))
    res = optimize(lambda cfg: ([{"q": cfg["q"]}], {}), object(), {"q": [0.1]},
                   objective=lambda m, r: r["final_equity"], capture_returns=True)
    r = res.trials[0].returns
    assert r == pytest.approx([0.10, -0.10])   # 110/100-1, 99/110-1


def test_capture_returns_none_on_empty_and_error(monkeypatch):
    def fake(s, c, ic, options=None):
        return {} if float(s[0]["q"]) == 0.5 else _result_with_curve([100.0, 101.0])
    def build(cfg):
        if cfg["q"] == 0.9:
            raise RuntimeError("boom")
        return [{"q": cfg["q"]}], {}
    _patch_engine(monkeypatch, fake)
    res = optimize(build, object(), {"q": [0.1, 0.5, 0.9]},
                   objective=lambda m, r: r["final_equity"], capture_returns=True)
    by = {t.config["q"]: t for t in res.trials}
    assert by[0.1].returns == pytest.approx([0.01])
    assert by[0.5].returns is None and by[0.9].returns is None
