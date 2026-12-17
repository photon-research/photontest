"""The MCP/agent overfit gate's DSR multiplicity N must be the DURABLE cross-session count (R1.3).

``run_optimize(overfit_gate=True)`` records every trial config into the durable ``TrialRegistry``
(content-addressed, keyed by the SAME semantic experiment key PhotonDesk uses:
strategy identity | param-space hash | objective | data fingerprint) and threads the accumulated
``trial_count`` into the gate as ``n_trials_override``. So a SECOND optimize over the same
experiment — even in a fresh ``AgentSession`` (process-volatile in-memory cache gone) — sees the
prior trials in ``n_trials``. The ``optimization_id`` stays a volatile cache key and is NOT reused.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    not Path(__file__).parent.parent.joinpath("photontest/__init__.py").exists(),
    reason="photontest not available",
)


def _seed_portfolio(name: str):
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.portfolio_store import get_portfolio_store

    store = get_portfolio_store()
    store.save(PortfolioConfig(
        name=name, initial_capital=100_000.0, engine_options={},
        data_source="demo_etf", start_date="2022-01-03", end_date="2022-06-30",
        strategies=[StrategyConfig(
            name="trend", side="long", entry_setup="C > MA(C, lookback)",
            exit_rule="bars_held >= 999", max_positions=1, qty_type="percent",
            quantity=0.5, indicators=["ma"], vars={"lookback": "20"})]))


def _patch_seams(monkeypatch):
    """Real session/optimizer code; only the loader + engine seams are faked (as in the CI gate)."""
    import photontest_agent.session as SESSION
    import photontest.research.optimizer as OPT

    idx = pd.MultiIndex.from_product(
        [pd.date_range("2022-01-03", periods=120, freq="B"), ["AAA"]], names=["date", "symbol"])
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 1e6}, index=idx)
    monkeypatch.setattr(SESSION.AgentSession, "_load_portfolio_df",
                        lambda self, *a, **k: (df, None))

    def fake_engine(strategies, cache, initial_capital, options=None):
        # Tolerate float-valued lookbacks (random search draws continuous (lo, hi) points).
        lb = int(float(getattr(strategies[0], "vars", {}).get("lookback", 20)))
        rng = np.random.default_rng(lb)
        rets = rng.normal(0.0004 * lb, 0.002, size=120)
        eq = (100_000.0 * np.cumprod(1.0 + rets)).tolist()
        return {"equity_curve": [100_000.0] + eq, "final_equity": eq[-1],
                "initial_capital": 100_000.0, "trades": []}
    monkeypatch.setattr(OPT._eng, "run_backtest_advanced_fast", fake_engine)


def _new_session(registry_path: Path):
    from photontest_agent import AgentSession
    from photontest_agent.session import AgentSessionConfig
    return AgentSession(AgentSessionConfig(trial_registry_path=str(registry_path)))


def test_overfit_gate_n_accumulates_across_runs_and_fresh_sessions(monkeypatch, tmp_path):
    _seed_portfolio("durable_n")
    _patch_seams(monkeypatch)
    reg = tmp_path / "trial_registry.db"

    space = {"strategy.trend.lookback": [10, 20, 30, 40, 50, 60]}
    kwargs = dict(portfolio_name="durable_n", param_space=space,
                  objective="car_mdd", overfit_gate=True)

    # Run 1 in a fresh session bound to the durable registry: N == this run's trial count.
    s1 = _new_session(reg)
    out1 = s1.run_optimize(**kwargs)
    assert "overfit" in out1, out1
    n1 = out1["overfit"]["n_trials"]
    assert n1 == 6, out1

    # Run 2 in a BRAND-NEW session (in-memory cache gone) over the SAME experiment + SAME registry:
    # the prior 6 distinct configs are already recorded, so the durable N stays 6 (idempotent dedupe),
    # NOT a fresh 6 that ignores history.
    s2 = _new_session(reg)
    out2 = s2.run_optimize(**kwargs)
    assert out2["overfit"]["n_trials"] == 6, out2

    # ids are volatile cache keys — never reused across runs/sessions.
    assert out2["optimization_id"] != out1["optimization_id"]


def test_overfit_gate_n_accumulates_distinct_configs_same_experiment(monkeypatch, tmp_path):
    """Two random searches over the SAME (strategy, param-space, objective, data) key but different
    seeds draw DISTINCT configs, so the durable N GROWS (6 -> 12) — the cross-session accumulation
    the single-sweep ``len(ok_trials)`` could never capture."""
    _seed_portfolio("accum_n")
    _patch_seams(monkeypatch)
    reg = tmp_path / "trial_registry.db"
    # Same continuous (lo, hi) param-space => same param_space_hash => same experiment key.
    space = {"strategy.trend.lookback": (10.0, 60.0)}

    s1 = _new_session(reg)
    out1 = s1.run_optimize(portfolio_name="accum_n", param_space=space,
                           objective="car_mdd", method="random", n_iter=6, seed=0,
                           overfit_gate=True)
    assert out1["overfit"]["n_trials"] == 6, out1

    s2 = _new_session(reg)
    out2 = s2.run_optimize(portfolio_name="accum_n", param_space=space,
                           objective="car_mdd", method="random", n_iter=6, seed=1,
                           overfit_gate=True)
    # Distinct continuous draws => 12 distinct configs recorded under the same key.
    assert out2["overfit"]["n_trials"] == 12, out2
    assert out2["n_trials_persisted"] == 12, out2


def test_overfit_gate_n_is_isolated_by_experiment_key(monkeypatch, tmp_path):
    """A different objective is a different experiment key, so its N does NOT inherit the other's."""
    _seed_portfolio("iso_n")
    _patch_seams(monkeypatch)
    reg = tmp_path / "trial_registry.db"
    space = {"strategy.trend.lookback": [10, 20, 30, 40, 50, 60]}

    s1 = _new_session(reg)
    out1 = s1.run_optimize(portfolio_name="iso_n", param_space=space,
                           objective="car_mdd", overfit_gate=True)
    assert out1["overfit"]["n_trials"] == 6

    # Same strategy/param-space/data but a DIFFERENT objective -> different key -> independent N.
    s2 = _new_session(reg)
    out2 = s2.run_optimize(portfolio_name="iso_n", param_space=space,
                           objective="Sharpe", overfit_gate=True)
    assert out2["overfit"]["n_trials"] == 6, out2
