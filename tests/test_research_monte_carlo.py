"""Behavior checks for the headless Monte-Carlo robustness kernels."""
import numpy as np
import pytest

from photontest.research import monte_carlo as mc


def test_sample_kinds_and_transformations_are_explicit_and_deterministic():
    trade_a = mc.monte_carlo_trades([0.02, -0.01, 0.03], n_sims=20, seed=7)
    trade_b = mc.monte_carlo_trades([0.02, -0.01, 0.03], n_sims=20, seed=7)
    iid = mc.monte_carlo_returns([0.01, -0.02, 0.03], block_size=1, n_sims=20, seed=7)
    residual = mc.monte_carlo_returns(
        [0.01, -0.02, 0.03], block_size=2, n_sims=20, seed=7, sample_kind="residual"
    )

    assert trade_a.sample_kind == "trade"
    assert trade_a.transformation == "trade_pnl_contribution_order_permutation"
    assert trade_a.sample_descriptor["role"] == "monte_carlo"
    assert trade_a.equity_percentiles == trade_b.equity_percentiles
    assert iid.sample_kind == "return"
    assert iid.transformation == "iid_return_bootstrap"
    assert residual.sample_kind == "residual"
    assert residual.transformation == "block_residual_bootstrap"


def test_trade_shuffle_uses_account_contribution_and_terminal_pnl_is_invariant():
    trades = [
        {"entry_price": 100.0, "shares": 10, "pnl": 100.0},
        {"entry_price": 50.0, "shares": 20, "pnl": -25.0},
    ]
    result = mc.monte_carlo_trades(
        trades,
        initial_capital=1_000_000.0,
        method="shuffle",
        n_sims=50,
        seed=9,
    )

    assert result.final_return_distribution == pytest.approx([0.000075] * 50)
    assert result.final_return_dist["std"] == pytest.approx(0.0, abs=1e-15)


def test_permutation_preserves_final_equity():
    pnls = [0.01, -0.02, 0.03, -0.01, 0.02]
    result = mc.monte_carlo_trades(pnls, method="shuffle", n_sims=200, seed=0)
    assert abs(result.final_return_dist["std"]) < 1e-9


def test_bootstrap_varies_final_equity():
    pnls = [0.01, -0.02, 0.03, -0.01, 0.02]
    result = mc.monte_carlo_trades(pnls, method="bootstrap", n_sims=500, seed=0)
    assert result.final_return_dist["std"] > 0


def test_block_bootstrap_preserves_ar1_autocorr_better_than_iid():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 0.01, 2000)
    values = np.zeros(2000)
    for i in range(1, 2000):
        values[i] = 0.8 * values[i - 1] + e[i]
    iid = mc.monte_carlo_returns(values, block_size=1, n_sims=200, seed=1)
    block = mc.monte_carlo_returns(values, block_size=50, n_sims=200, seed=1)
    assert block.lag1_autocorr_mean > iid.lag1_autocorr_mean


def test_ruin_monotone_in_threshold():
    result = mc.monte_carlo_trades(
        [0.05, -0.10, 0.03, -0.08],
        method="bootstrap",
        n_sims=1000,
        seed=0,
        ruin_thresholds=(0.25, 0.5),
    )
    assert result.risk_of_ruin["0.25"] >= result.risk_of_ruin["0.5"]


def test_seed_reproducible():
    first = mc.monte_carlo_returns([0.01, -0.01, 0.02], block_size=2, n_sims=100, seed=7)
    second = mc.monte_carlo_returns([0.01, -0.01, 0.02], block_size=2, n_sims=100, seed=7)
    assert first.equity_percentiles["p50"] == second.equity_percentiles["p50"]
