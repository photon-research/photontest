"""Unit tests for MonteCarloService — trade shuffle."""

import json
import math

import numpy as np
import pytest

from photondesk.db import get_connection, init_db
from photondesk.services.monte_carlo import MonteCarloService


@pytest.fixture()
def mc_service(tmp_path):
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = get_connection(db_path)
    # Seed the required parent rows
    now = "2026-01-01T00:00:00Z"
    conn.execute(
        "INSERT INTO sessions (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        ("s1", "Test", now, now),
    )
    conn.execute(
        "INSERT INTO runs (id, session_id, run_number, status, created_at) VALUES (?, ?, ?, ?, ?)",
        ("r1", "s1", 1, "completed", now),
    )
    conn.commit()
    yield MonteCarloService(conn)
    conn.close()


SAMPLE_TRADES = [
    {"pnl": 5_000.0, "pnl_pct": 0.05},
    {"pnl": -2_000.0, "pnl_pct": -0.02},
    {"pnl": 3_000.0, "pnl_pct": 0.03},
    {"pnl": -1_000.0, "pnl_pct": -0.01},
    {"pnl": 4_000.0, "pnl_pct": 0.04},
]


def test_cancel_and_restart_recovery_are_terminal_and_late_completion_cannot_win(mc_service):
    mc_service.create_job("cancelled", "r1", "monte_carlo", "trade_shuffle", {})
    assert mc_service.cancel_job("cancelled") is True
    assert mc_service.cancel_job("cancelled") is False
    mc_service._complete_job("cancelled", {"partial": True}, 1)
    cancelled = mc_service.get_job("cancelled")
    assert cancelled["status"] == "cancelled"
    assert cancelled["result_data"] is None

    mc_service.create_job("interrupted", "r1", "monte_carlo", "trade_shuffle", {})
    mc_service._update_progress("interrupted", 10)
    assert mc_service.recover_interrupted_jobs() == 1
    recovered = mc_service.get_job("interrupted")
    assert recovered["status"] == "orphaned"
    assert "restarted" in recovered["error_message"]


def test_trade_shuffle_deterministic(mc_service):
    """Same seed produces identical percentile curves across runs."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100, "seed": 42})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=100,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=42,
    )
    job1 = mc_service.get_job("j1")

    mc_service.create_job("j2", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100, "seed": 42})
    mc_service.start_trade_shuffle(
        job_id="j2",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=100,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=42,
    )
    job2 = mc_service.get_job("j2")

    r1 = json.loads(job1["result_data"])
    r2 = json.loads(job2["result_data"])
    assert r1["percentile_curves"]["p50"] == r2["percentile_curves"]["p50"]


def test_trade_shuffle_curve_shape(mc_service):
    """Each percentile curve has N+1 points starting at initial_capital."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 50, "seed": 1})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=50,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=1,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    assert job["status"] == "completed"
    for key in ["p5", "p25", "p50", "p75", "p95"]:
        curve = result["percentile_curves"][key]
        assert len(curve) == len(SAMPLE_TRADES) + 1
        assert curve[0] == pytest.approx(100_000)


def test_trade_shuffle_original_curve(mc_service):
    """Original curve is the equity from trades in their given order."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 10, "seed": 0})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=10,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=0,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    original = result["original_curve"]
    # Realized dollar PnL contributions accumulate on the account ledger.
    expected = [100_000]
    capital = 100_000
    for t in SAMPLE_TRADES:
        capital += t["pnl"]
        expected.append(capital)
    for i in range(len(expected)):
        assert original[i] == pytest.approx(expected[i], rel=1e-6)


def test_trade_shuffle_matches_core_for_non_default_capital(mc_service):
    from photontest.research import monte_carlo as core

    capital = 1_000_000.0
    trades = [
        {"entry_price": 100.0, "shares": 10, "pnl": 100.0},
        {"entry_price": 50.0, "shares": 20, "pnl": -25.0},
    ]
    expected = core.monte_carlo_trades(
        trades,
        initial_capital=capital,
        method="shuffle",
        n_sims=40,
        seed=11,
    )
    mc_service.create_job("golden-trade", "r1", "monte_carlo", "trade_shuffle", {})
    mc_service.start_trade_shuffle(
        "golden-trade", trades, capital, 40, {}, seed=11
    )
    actual = json.loads(mc_service.get_job("golden-trade")["result_data"])

    assert actual["transformation"] == expected.transformation
    assert actual["percentile_curves"]["p50"] == pytest.approx(
        np.asarray(expected.equity_percentiles["p50"]) * capital
    )
    assert actual["metric_distributions"]["final_return"] == pytest.approx(
        expected.final_return_distribution
    )


def test_trade_shuffle_metric_distributions(mc_service):
    """Only economically meaningful path metrics are published for trade samples."""
    n_sim = 200
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": n_sim, "seed": 7})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=n_sim,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=7,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    assert set(result["metric_distributions"]) == {"max_dd", "final_return"}
    for metric in ["max_dd", "final_return"]:
        assert len(result["metric_distributions"][metric]) == n_sim


def test_trade_shuffle_summary_stats_keys(mc_service):
    """Summary stats contain expected keys for each metric."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 50, "seed": 0})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=50,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=0,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    for metric in ["max_dd", "final_return"]:
        stats = result["summary_stats"][metric]
        for key in ["mean", "median", "std", "p5", "p25", "p75", "p95"]:
            assert key in stats


def test_trade_shuffle_original_rank(mc_service):
    """Original rank shows percentile of actual result within distribution."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 500, "seed": 99})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=SAMPLE_TRADES,
        initial_capital=100_000,
        n_simulations=500,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=99,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    assert "final_return" not in result["original_rank"]
    for metric in ["max_dd"]:
        rank = result["original_rank"][metric]
        assert "value" in rank
        assert "percentile" in rank
        assert 0 <= rank["percentile"] <= 100


def test_trade_shuffle_single_trade(mc_service):
    """Single trade: all simulations are identical (no permutation possible)."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 50, "seed": 0})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=[{"pnl": 5_000.0, "pnl_pct": 0.05}],
        initial_capital=100_000,
        n_simulations=50,
        original_metrics={"Sharpe": 0, "MaxDD": 0, "CAGR": 0.05},
        seed=0,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    # All percentile curves should be identical
    assert result["percentile_curves"]["p5"] == result["percentile_curves"]["p95"]


def test_trade_shuffle_all_winners_maxdd(mc_service):
    """All winning trades: MaxDD should be 0 for every simulation."""
    all_wins = [{"pnl": 1_000.0, "pnl_pct": 0.01} for _ in range(10)]
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100, "seed": 0})
    mc_service.start_trade_shuffle(
        job_id="j1",
        trades=all_wins,
        initial_capital=100_000,
        n_simulations=100,
        original_metrics={"Sharpe": 2.0, "MaxDD": 0.0, "CAGR": 0.10},
        seed=0,
    )
    job = mc_service.get_job("j1")
    result = json.loads(job["result_data"])
    for dd in result["metric_distributions"]["max_dd"]:
        assert dd == pytest.approx(0.0, abs=1e-10)


def test_create_and_get_job(mc_service):
    """create_job persists and get_job retrieves."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100})
    job = mc_service.get_job("j1")
    assert job is not None
    assert job["status"] == "pending"
    assert job["type"] == "monte_carlo"
    assert job["method"] == "trade_shuffle"


def test_list_jobs(mc_service):
    """list_jobs returns all jobs for a given run_id."""
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100})
    mc_service.create_job("j2", "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": 100})
    jobs = mc_service.list_jobs("r1")
    assert len(jobs) == 2


def test_find_cached_hit(mc_service):
    """find_cached returns job_id when matching completed job exists."""
    config = {"n_simulations": 100, "seed": 42}
    mc_service.create_job("j1", "r1", "monte_carlo", "trade_shuffle", config)
    # Simulate completion
    mc_service._conn.execute(
        "UPDATE analysis_jobs SET status = 'completed' WHERE id = 'j1'"
    )
    mc_service._conn.commit()
    cached = mc_service.find_cached("r1", "monte_carlo", "trade_shuffle", config)
    assert cached == "j1"


def test_find_cached_miss(mc_service):
    """find_cached returns None when no matching completed job."""
    cached = mc_service.find_cached("r1", "monte_carlo", "trade_shuffle", {"n_simulations": 100})
    assert cached is None


# --- Returns bootstrap tests ---

SAMPLE_EQUITY_SERIES = {
    "dates": [f"2020-01-{d:02d}" for d in range(2, 22)],
    "curves": {
        "Combined": [
            100_000, 100_500, 101_000, 100_200, 100_800,
            101_500, 102_000, 101_200, 101_800, 102_500,
            103_000, 102_200, 102_800, 103_500, 104_000,
            103_200, 103_800, 104_500, 105_000, 105_500,
        ],
    },
}


def test_returns_bootstrap_deterministic(mc_service):
    """Same seed produces identical results."""
    for jid in ["j1", "j2"]:
        mc_service.create_job(jid, "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": 50, "seed": 42})
        mc_service.start_returns_bootstrap(
            job_id=jid,
            equity_series=SAMPLE_EQUITY_SERIES,
            initial_capital=100_000,
            n_simulations=50,
            original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
            seed=42,
        )
    r1 = json.loads(mc_service.get_job("j1")["result_data"])
    r2 = json.loads(mc_service.get_job("j2")["result_data"])
    assert r1["percentile_curves"]["p50"] == r2["percentile_curves"]["p50"]


def test_returns_bootstrap_curve_length(mc_service):
    """Bootstrap curves have same length as original daily returns + 1."""
    n_bars = len(SAMPLE_EQUITY_SERIES["curves"]["Combined"])
    mc_service.create_job("j1", "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": 20, "seed": 0})
    mc_service.start_returns_bootstrap(
        job_id="j1",
        equity_series=SAMPLE_EQUITY_SERIES,
        initial_capital=100_000,
        n_simulations=20,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=0,
    )
    result = json.loads(mc_service.get_job("j1")["result_data"])
    # n_bars data points -> n_bars-1 returns -> curve of length n_bars
    for key in ["p5", "p25", "p50", "p75", "p95"]:
        assert len(result["percentile_curves"][key]) == n_bars


def test_returns_bootstrap_metric_distributions(mc_service):
    """Metric distributions have correct length."""
    n_sim = 100
    mc_service.create_job("j1", "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": n_sim, "seed": 0})
    mc_service.start_returns_bootstrap(
        job_id="j1",
        equity_series=SAMPLE_EQUITY_SERIES,
        initial_capital=100_000,
        n_simulations=n_sim,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=0,
    )
    result = json.loads(mc_service.get_job("j1")["result_data"])
    for metric in ["max_dd", "final_return"]:
        assert len(result["metric_distributions"][metric]) == n_sim
    assert result["sample_kind"] == "return"
    assert result["transformation"] == "iid_return_bootstrap"


def test_returns_bootstrap_too_short(mc_service):
    """Equity series with < 2 points fails gracefully."""
    mc_service.create_job("j1", "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": 10, "seed": 0})
    mc_service.start_returns_bootstrap(
        job_id="j1",
        equity_series={"curves": {"Combined": [100_000]}},
        initial_capital=100_000,
        n_simulations=10,
        original_metrics={},
        seed=0,
    )
    job = mc_service.get_job("j1")
    assert job["status"] == "failed"
    assert "too short" in job["error_message"].lower()


def test_returns_bootstrap_uses_portfolio_key(mc_service):
    """Falls back from 'Portfolio' to 'Combined' key in curves."""
    equity = {
        "curves": {
            "Portfolio": SAMPLE_EQUITY_SERIES["curves"]["Combined"],
        },
    }
    mc_service.create_job("j1", "r1", "monte_carlo", "returns_bootstrap", {"n_simulations": 10, "seed": 0})
    mc_service.start_returns_bootstrap(
        job_id="j1",
        equity_series=equity,
        initial_capital=100_000,
        n_simulations=10,
        original_metrics={"Sharpe": 1.0, "MaxDD": -0.05, "CAGR": 0.10},
        seed=0,
    )
    job = mc_service.get_job("j1")
    assert job["status"] == "completed"


@pytest.mark.parametrize("method", ["start_returns_bootstrap", "start_block_bootstrap"])
def test_a_deposit_is_no_gain_in_the_bootstrap(mc_service, method):
    """A flat account that receives 50,000 earned nothing; without saved returns the job says why it stops."""
    flat = {"curves": {"Combined": [100_000.0] * 10 + [150_000.0] * 10}}
    funded = [{"name": "T", "owner_cash_in_out": [["2024-01-15", 50_000]]}]
    kept = {"realtest_compounded": True, "realtest_start_equity": 100_000.0, "realtest_period_profit": [0.0] * 20,
            "realtest_period_allocation": [100_000.0] * 11 + [150_000.0] * 9}
    for job, series, strategies in (("saved", {**flat, "realtest_accounting": kept}, funded),
                                    ("not_saved", flat, funded)):
        mc_service.create_job(job, "r1", "monte_carlo", method, {})
        getattr(mc_service, method)(job, series, 100_000, 20, {}, seed=1, strategies=strategies)
    result = json.loads(mc_service.get_job("saved")["result_data"])
    assert result["metric_distributions"]["final_return"] == pytest.approx([0.0] * 20)
    job = mc_service.get_job("not_saved")
    assert job["status"] == "failed" and "deposits or withdrawals" in job["error_message"]
