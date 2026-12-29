"""P3-D3: backtest-overfitting statistics (PSR / DSR / PBO-CSCV).

Verifies the normal CDF/inverse round-trip, PSR properties (probability in [0,1]; rises with the
edge; ~0.5 for a borderline series), DSR penalizing multiple testing, and PBO via CSCV
discriminating a genuine-edge config set (PBO ~0) from pure-noise configs (PBO ~0.5).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from photontest.metrics import overfitting as OF


def test_norm_cdf_ppf_roundtrip():
    assert OF._norm_cdf(0.0) == pytest.approx(0.5, abs=1e-9)
    for x in (-2.0, -0.5, 0.3, 1.5, 2.5):
        assert OF._norm_ppf(OF._norm_cdf(x)) == pytest.approx(x, abs=1e-6)
    assert OF._norm_ppf(0.975) == pytest.approx(1.959964, abs=1e-4)  # known z_0.975


def test_psr_bounds_and_monotonic_in_edge():
    rng = np.random.default_rng(0)
    flat = rng.normal(0.0, 0.01, size=500)        # ~zero mean => borderline
    edge = rng.normal(0.02, 0.01, size=500)       # strong positive Sharpe
    psr_flat = OF.probabilistic_sharpe_ratio(flat, sr_benchmark=0.0)
    psr_edge = OF.probabilistic_sharpe_ratio(edge, sr_benchmark=0.0)
    assert 0.0 <= psr_flat <= 1.0 and 0.0 <= psr_edge <= 1.0
    assert psr_edge > 0.99            # clear edge => almost surely > 0 Sharpe
    assert psr_flat < 0.9             # borderline => not confidently positive
    # PSR falls as the benchmark Sharpe rises
    assert OF.probabilistic_sharpe_ratio(edge, sr_benchmark=0.0) > \
           OF.probabilistic_sharpe_ratio(edge, sr_benchmark=2.0)


def test_psr_none_on_degenerate():
    assert OF.probabilistic_sharpe_ratio([1.0, 1.0], sr_benchmark=0.0) is None  # <3 samples
    assert OF.probabilistic_sharpe_ratio([0.01] * 50, sr_benchmark=0.0) is None  # zero variance


def test_expected_max_sharpe_rises_with_trials():
    rng = np.random.default_rng(1)
    trial_sharpes = rng.normal(0.0, 0.1, size=200)
    e_small = OF.expected_max_sharpe(trial_sharpes, n_trials=2)
    e_big = OF.expected_max_sharpe(trial_sharpes, n_trials=1000)
    assert 0.0 < e_small < e_big  # more trials => higher expected max under the null


def test_deflated_sharpe_penalizes_multiple_testing():
    rng = np.random.default_rng(2)
    # MODERATE per-period Sharpe (~0.05) so PSR isn't saturated at 1.0 and is sensitive to the
    # deflation benchmark; a strong Sharpe would saturate and mask the effect.
    returns = rng.normal(0.001, 0.02, size=250)             # Sharpe ~0.05
    trial_sharpes = rng.normal(0.0, 0.1, size=100)          # spread of trial Sharpes
    dsr_few = OF.deflated_sharpe_ratio(returns, trial_sharpes, n_trials=2)
    dsr_many = OF.deflated_sharpe_ratio(returns, trial_sharpes, n_trials=5000)
    assert dsr_few is not None and dsr_many is not None
    assert dsr_many < dsr_few  # deflating against many trials lowers confidence
    assert 0.0 <= dsr_many <= 1.0 and 0.0 <= dsr_few <= 1.0


def test_pbo_low_for_genuine_edge():
    # config 0 has a real positive drift every period; the rest are pure noise. The IS-best should
    # be config 0 and it should also win OOS => PBO ~ 0.
    rng = np.random.default_rng(3)
    T, N = 240, 8
    M = rng.normal(0.0, 0.01, size=(T, N))
    M[:, 0] += 0.01  # genuine edge
    res = OF.probability_of_backtest_overfitting(M, n_splits=8)
    assert res["status"] == "ok"
    assert res["pbo"] < 0.2


def test_pbo_pure_noise_averages_near_half():
    # PBO -> ~0.5 for pure overfitting only IN EXPECTATION over realizations; a single matrix is a
    # noisy draw, so average over several to test the theoretical property robustly.
    rng = np.random.default_rng(4)
    pbos = []
    for _ in range(6):
        M = rng.normal(0.0, 0.01, size=(360, 24))
        r = OF.probability_of_backtest_overfitting(M, n_splits=10)
        assert r["status"] == "ok"
        pbos.append(r["pbo"])
    assert 0.35 <= float(np.mean(pbos)) <= 0.65


def test_pbo_discriminates_noise_from_genuine_edge():
    # A genuine-edge config set overfits FAR less than pure noise (averaged over realizations).
    rng = np.random.default_rng(5)
    edge_pbos, noise_pbos = [], []
    for _ in range(6):
        M_edge = rng.normal(0.0, 0.01, size=(360, 24))
        M_edge[:, 0] += 0.01  # config 0 has a real edge
        M_noise = rng.normal(0.0, 0.01, size=(360, 24))
        edge_pbos.append(OF.probability_of_backtest_overfitting(M_edge, n_splits=10)["pbo"])
        noise_pbos.append(OF.probability_of_backtest_overfitting(M_noise, n_splits=10)["pbo"])
    assert float(np.mean(edge_pbos)) < 0.15
    assert float(np.mean(noise_pbos)) > float(np.mean(edge_pbos)) + 0.2


def test_pbo_does_not_rank_settings_that_never_trade():
    noise = np.random.default_rng(6).normal(0.0, 0.01, size=(240, 6))
    alone = OF.probability_of_backtest_overfitting(noise, n_splits=8)["pbo"]
    with_idle = OF.probability_of_backtest_overfitting(np.c_[noise, np.zeros((240, 6))], n_splits=8)["pbo"]
    assert alone > 0 and with_idle == alone
    one = OF.probability_of_backtest_overfitting(np.c_[noise[:, :1], np.zeros((240, 6))], n_splits=8)
    assert one["status"] == "insufficient_data" and one["pbo"] is None


def test_pbo_insufficient_data():
    res = OF.probability_of_backtest_overfitting(np.zeros((3, 1)), n_splits=8)
    assert res["status"] == "insufficient_data" and res["pbo"] is None
