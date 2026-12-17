"""White's Reality Check + Hansen's SPA on a stationary bootstrap.

Separate formula-level tests for RC and SPA (observed stat, studentization, benchmark_col,
inferior-model truncation, bootstrap-index properties, NaN handling) + calibration on noise.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.research.reality_check import (
    reality_check_spa, _stationary_bootstrap_indices,
)


def test_observed_rc_and_spa_statistics_are_exposed():
    # Deterministic reference fixture: 3 models, hand-checkable means.
    loss = np.array([[1.0, 0.0, -1.0],
                     [1.0, 0.0, -1.0],
                     [1.0, 0.0, -1.0],
                     [1.0, 0.0, -1.0]], dtype=float)   # d̄ = [1, 0, -1], T=4
    out = reality_check_spa(loss, n_boot=200, block_size=2, seed=0)
    # White RC observed = max_k sqrt(T)*d̄_k = sqrt(4)*1 = 2.0 (best model = col 0)
    assert out["rc_stat"] == pytest.approx(2.0)
    assert out["best_model"] == 0
    # SPA observed is studentized: present, finite, and >= 0 here (best model has positive edge).
    assert out["spa_stat"] is not None and np.isfinite(out["spa_stat"]) and out["spa_stat"] >= 0.0


def test_benchmark_col_excludes_benchmark_and_subtracts_it():
    # col 0 is the benchmark; only cols 1,2 compete, measured as excess over col 0.
    loss = np.tile(np.array([0.5, 0.7, 0.2]), (50, 1)).astype(float)
    out = reality_check_spa(loss, benchmark_col=0, n_boot=200, block_size=5, seed=1)
    assert out["n_models"] == 2                       # benchmark excluded from the competing set
    assert out["best_model"] in (1, 2)


def test_inferior_model_changes_spa_not_rc():
    rng = np.random.default_rng(2)
    base = rng.normal(0.0, 1.0, size=(300, 6))
    worse = base.copy()
    worse[:, 0] -= 5.0                                # a deliberately terrible model
    a = reality_check_spa(base, n_boot=300, block_size=10, seed=7)
    b = reality_check_spa(worse, n_boot=300, block_size=10, seed=7)
    # White RC max is over the SAME good columns => p ~unchanged; SPA recovers power => p drops or equal.
    assert b["reality_check_p"] == pytest.approx(a["reality_check_p"], abs=0.05)
    assert b["spa_p"] <= a["spa_p"] + 1e-9


def test_zero_variance_column_does_not_produce_inf():
    loss = np.zeros((40, 4))
    loss[:, 1] = 0.01                                 # constant column => zero variance
    out = reality_check_spa(loss, n_boot=100, block_size=4, seed=0)
    assert out["status"] == "ok"
    assert np.isfinite(out["spa_stat"])               # studentized term excluded, not inf


def test_nan_input_is_insufficient_data():
    loss = np.full((50, 3), np.nan)
    out = reality_check_spa(loss, n_boot=10, block_size=2, seed=0)
    assert out["status"] == "insufficient_data" and out["reality_check_p"] is None


def test_stationary_bootstrap_index_properties():
    rng = np.random.default_rng(11)
    idx = _stationary_bootstrap_indices(T=100, block_size=10, rng=rng)
    assert idx.shape == (100,)
    assert idx.min() >= 0 and idx.max() < 100
    # determinism for a fresh rng with the same seed
    idx2 = _stationary_bootstrap_indices(T=100, block_size=10, rng=np.random.default_rng(11))
    idx3 = _stationary_bootstrap_indices(T=100, block_size=10, rng=np.random.default_rng(11))
    assert np.array_equal(idx2, idx3)


def test_pure_noise_universe_is_not_significant():
    rng = np.random.default_rng(0)
    # 200 periods x 25 zero-mean models => best-of-25 should NOT look significant
    loss = rng.normal(0.0, 1.0, size=(200, 25))
    out = reality_check_spa(loss, n_boot=500, block_size=10, seed=1)
    assert out["status"] == "ok"
    assert out["reality_check_p"] > 0.10
    assert out["spa_p"] > 0.10


def test_one_genuinely_skilled_model_is_significant():
    rng = np.random.default_rng(2)
    loss = rng.normal(0.0, 1.0, size=(400, 20))
    loss[:, 7] += 0.5   # column 7 has a real positive edge
    out = reality_check_spa(loss, n_boot=500, block_size=10, seed=3)
    assert out["reality_check_p"] < 0.05
    assert out["spa_p"] < 0.05


def test_deterministic_for_fixed_seed():
    rng = np.random.default_rng(4)
    loss = rng.normal(0.0, 1.0, size=(120, 8))
    a = reality_check_spa(loss, n_boot=300, block_size=8, seed=9)
    b = reality_check_spa(loss, n_boot=300, block_size=8, seed=9)
    assert a == b


def test_insufficient_data_status():
    out = reality_check_spa(np.zeros((1, 3)), n_boot=10, block_size=2, seed=0)
    assert out["status"] == "insufficient_data" and out["reality_check_p"] is None
