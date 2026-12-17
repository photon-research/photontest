"""Review batch P1-10: research gates (2026-11-03 stack review)."""
from __future__ import annotations

import argparse
import math
import random

import numpy as np
import pandas as pd
import pytest


def _df(closes, symbol="AAA"):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, symbol))
        data["O"].append(c)
        data["H"].append(c + 0.01)
        data["L"].append(c - 0.01)
        data["C"].append(float(c))
        data["V"].append(1000.0)
    return pd.DataFrame(
        data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])
    ).sort_index()


def _build_q(cfg):
    from photontest.advanced_strategy import AdvancedStrategy

    s = AdvancedStrategy(name="m", side="long", entry_setup="C > 0", exit_rule="0",
                         max_positions=1, qty_type="percent", quantity=cfg["q"])
    return [s], {"liquidate_on_end": True}


def test_purged_cv_training_score_ignores_test_ramp() -> None:
    """RES-00: fold 2 tests the ramp 100 -> 200; its training bars (before and after) are flat,
    so a held position must not book the ramp as a training gain."""
    from photontest.research.walk_forward import cross_validated_optimize

    closes = [100.0] * 10 + [100.0 + 10 * (i + 1) for i in range(10)] + [200.0] * 20
    res = cross_validated_optimize(
        _build_q, _df(closes), {"q": [0.2, 0.9]},
        objective=lambda m, r: r.get("final_equity") - 100_000.0,
        n_splits=4, warmup_bars=0,
    )
    for row in res.scored:
        fold2 = row.fold_results[1]
        assert fold2["training_status"] == "ok"
        assert fold2["training_score"] == pytest.approx(0.0, abs=1e-6)
        # fold 1 trains on bars 10..39, one segment that holds the ramp
        assert row.fold_results[0]["training_score"] > 1_000.0


def test_max_drawdown_preset_picks_smallest_drawdown() -> None:
    """RES-01: MaxDD is a positive magnitude, so the preset defaults to direction min."""
    from photontest.research import cli
    from photontest.research.optimizer import resolve_objective

    assert resolve_objective("max_drawdown")({"MaxDD": 25.0}, {}) == 25.0
    no_flag = argparse.Namespace(direction=None)
    assert cli._direction(no_flag, {}, "max_drawdown") == "min"
    assert cli._direction(no_flag, {}, "sharpe") == "max"
    assert cli._direction(no_flag, {"direction": "max"}, "max_drawdown") == "max"
    assert cli._direction(argparse.Namespace(direction="max"), {}, "max_drawdown") == "max"


def test_genetic_elite_after_failed_last_trial() -> None:
    """RES-03: a generation whose last trial fails still selects its elite."""
    from photontest.research.search import make_searcher

    searcher = make_searcher("genetic", {"x": (0.0, 1.0)}, direction="max", n_iter=48, seed=3)
    for _ in range(48):
        cfg = searcher.ask()
        if cfg is None:
            break
        slot = searcher.proposed % searcher.pop_size
        searcher.tell(cfg, None if slot == 0 else cfg["x"])
    assert searcher.elite, "the elite must be selected at every generation boundary"


def test_random_int_range_gives_ints() -> None:
    """RES-04: an int (lo, hi) tuple samples ints in random search, as in the adaptive searchers."""
    from photontest.research.optimizer import _random_configs

    configs = _random_configs({"n": (5, 50), "w": (0.1, 0.9), "c": ["a", "b"]}, 30, seed=1)
    assert all(isinstance(c["n"], int) and 5 <= c["n"] <= 50 for c in configs)
    assert all(isinstance(c["w"], float) for c in configs)
    assert {c["c"] for c in configs} <= {"a", "b"}


def test_missing_pbo_sorts_last() -> None:
    """RES-05: rows without a PBO go to the bottom, ascending or descending."""
    from photontest.research.experiment_registry import _sort_value

    rows = [{"id": "none", "pbo": None, "dsr": None}, {"id": "a", "pbo": 0.4, "dsr": 0.9},
            {"id": "b", "pbo": 0.1, "dsr": 0.5}]
    asc = sorted(rows, key=lambda r: _sort_value(r, "pbo", descending=False))
    assert [r["id"] for r in asc] == ["b", "a", "none"]
    desc = sorted(rows, key=lambda r: _sort_value(r, "dsr", descending=True), reverse=True)
    assert [r["id"] for r in desc] == ["a", "b", "none"]


def test_widened_grid_keeps_earlier_trials_in_n(tmp_path) -> None:
    """RES-06: honest N counts every distinct config tried on the same strategy and data,
    whatever the param space or objective of the sweep that tried it."""
    from photontest.research.trial_registry import TrialRegistry, registry_key

    reg = TrialRegistry(tmp_path / "trials.sqlite")
    first = registry_key(strategy_hash="s1", param_space_hash="p1", objective="sharpe",
                         data_fingerprint="d1")
    widened = registry_key(strategy_hash="s1", param_space_hash="p2", objective="cagr",
                           data_fingerprint="d1")
    other_data = registry_key(strategy_hash="s1", param_space_hash="p2", objective="cagr",
                              data_fingerprint="d2")
    reg.record_trials(first, ["c1", "c2", "c3"])
    reg.record_trials(widened, ["c3", "c4"])
    reg.record_trials(other_data, ["c9"])
    assert reg.trial_count(widened) == 4
    assert reg.trial_count(first) == 4
    assert reg.trial_count(other_data) == 1
    reg.close()


@pytest.mark.parametrize("n_configs", [2, 3, 4, 5])
def test_pbo_null_matches_documented_rule(n_configs: int) -> None:
    """MET-00/MET-16: under pure noise the IS-best's OOS rank is uniform on 1..N, so the
    rank/N rule gives PBO floor(N/2)/N: 0.5 for even N, slightly lower for odd N (documented)."""
    from photontest.metrics.overfitting import probability_of_backtest_overfitting

    rng = np.random.default_rng(7)
    values = [
        probability_of_backtest_overfitting(rng.normal(0, 0.01, size=(160, n_configs)), 8)["pbo"]
        for _ in range(300)
    ]
    expected = (n_configs // 2) / n_configs
    assert abs(float(np.mean(values)) - expected) < 0.04


def test_expectancy_1y_uses_dated_trades() -> None:
    """MET-01: Expectancy_1Y averages the trades that exited in the last year of bars."""
    from photontest.metrics import MetricsCalculator

    n_bars = 504  # two years of daily bars
    losers = [{"pnl": -1.0, "entry_price": 100.0, "shares": 1, "entry_date": i % 250,
               "exit_date": i % 250 + 1} for i in range(600)]
    winners = [{"pnl": 2.0, "entry_price": 100.0, "shares": 1, "entry_date": 300 + i,
                "exit_date": 301 + i} for i in range(20)]
    results = {"trades": losers + winners, "equity_curve": [100_000.0] * n_bars,
               "initial_capital": 100_000.0, "final_equity": 100_000.0}
    metrics = MetricsCalculator(results, periods_per_year=252).calculate_all()
    assert metrics["Expectancy_1Y"] == pytest.approx(2.0)
