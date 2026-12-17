"""Named objective presets resolve to real MetricsCalculator keys (incl. car_mdd)."""
from __future__ import annotations

import pytest

from photontest.research.optimizer import (
    OBJECTIVE_PRESETS,
    resolve_objective,
    validate_objective_label,
)


def test_car_mdd_aliases_mar():
    fn = resolve_objective("car_mdd")
    # MAR is the verified CAGR/|MaxDD| key produced by MetricsCalculator
    assert fn({"MAR": 1.4, "Sharpe": 0.2}, {}) == 1.4


def test_sharpe_preset_reads_metric():
    assert resolve_objective("sharpe")({"Sharpe": 1.1}, {}) == 1.1


def test_cagr_preset_reads_annualized_return_not_mar():
    assert resolve_objective("cagr")({"ROR": 0.12, "MAR": 1.4}, {}) == 0.12


def test_max_drawdown_preset_reads_maxdd_key():
    # MaxDD is a positive magnitude (25.0 = a 25% drawdown); the preset is paired with
    # direction="min" (the CLI default for it, RES-01); here we only resolve the key
    assert resolve_objective("max_drawdown")({"MaxDD": 25.0}, {}) == 25.0


def test_callable_passthrough():
    fn = resolve_objective(lambda m, r: r.get("final_equity"))
    assert fn({}, {"final_equity": 42.0}) == 42.0


def test_unknown_string_is_treated_as_raw_metric_key():
    # back-compat: an unknown name is looked up directly in metrics (today's behaviour)
    assert resolve_objective("SomeCustomMetric")({"SomeCustomMetric": 3.0}, {}) == 3.0


def test_presets_cover_realtest_objectives():
    for k in ("sharpe", "cagr", "max_drawdown", "car_mdd",
              "sortino", "calmar", "profit_factor", "total_return"):
        assert k in OBJECTIVE_PRESETS
    assert "sharpe_oos" not in OBJECTIVE_PRESETS


def test_objective_labels_do_not_claim_sample_ownership():
    with pytest.raises(ValueError, match=r"cannot end in \*_oos"):
        validate_objective_label("sharpe_oos")


def test_resolve_direction_defaults():
    from photontest.research.optimizer import resolve_direction
    assert resolve_direction("max_drawdown") == "min"
    assert resolve_direction("max_drawdown", "max") == "max"
    assert resolve_direction("sharpe") == "max"
    assert resolve_direction(lambda m, r: 0.0) == "max"


def test_optimize_max_drawdown_preset_picks_smallest_drawdown(monkeypatch):
    # E5: the Python API (not only the CLI) must minimise the MaxDD magnitude by default.
    from photontest.research import optimizer as OPT

    def fake(strategies, cache, initial_capital, options=None):
        dip = float(strategies[0]["dip"])
        curve = [100.0, 100.0 - dip, 101.0, 102.0]
        return {"equity_curve": curve, "final_equity": curve[-1],
                "initial_capital": 100.0, "trades": []}

    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake)
    res = OPT.optimize(lambda cfg: ([{"dip": cfg["dip"]}], {}), object(),
                       {"dip": [5.0, 1.0, 20.0]}, objective="max_drawdown")
    assert res.direction == "min"
    assert all(t.objective is not None for t in res.trials)
    assert res.best.config["dip"] == 1.0
