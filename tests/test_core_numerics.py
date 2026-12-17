"""Spike numerics match NumPy's reduction order and the engine's PriceRound rule."""
from __future__ import annotations

import math
import random
from decimal import Decimal

import numpy as np
import pytest

from photontest.engine.core.numerics import npsum, round_nearest, step_digits
from photontest.engine.driver_fill_math import round_price_nearest_step


def test_npsum_matches_numpy_reduce_and_nansum() -> None:
    rng = np.random.default_rng(7)
    for trial in range(400):
        rows = int(rng.integers(1, 45))
        cols = int(rng.integers(1, 900))
        values = np.zeros((rows, cols))
        k = int(rng.integers(0, rows * cols + 1))
        idx = rng.choice(rows * cols, size=k, replace=False)
        values.flat[idx] = rng.standard_normal(k) * 10 ** rng.uniform(-3, 7, size=k)
        if trial % 5 == 0:
            values.flat[idx[: k // 3]] = -0.0
        flat = values.ravel()
        got = npsum(flat, flat.size)
        want = float(np.add.reduce(values, axis=None))
        assert got == want and math.copysign(1, got) == math.copysign(1, want)
        for row in range(rows):
            assert npsum(values[row].copy(), cols) == float(np.nansum(values, axis=1)[row])


def test_round_nearest_matches_engine_tie_rule() -> None:
    rnd = random.Random(3)
    steps = [0.01, 0.05, 0.001, 0.25, 0.1, 1.0, 0.0001, 0.005, 0.03, 0.125, 5.0, 0.5, 2.0,
             # float32 ticks read through a float32 panel: decimals too long for the fast tie test
             float(np.float32(0.0001)), float(np.float32(0.1)), float(np.float32(1e-7))]
    for step in steps:
        s_int, e = step_digits(step)
        for _ in range(20_000):
            r = rnd.random()
            if r < 0.3:
                price = float(Decimal(rnd.randint(1, 2_000_000)) * Decimal(repr(step)) + Decimal(repr(step)) / 2)
            elif r < 0.5:
                price = float(Decimal(rnd.randint(1, 5_000_000)) * Decimal(repr(step)))
            elif r < 0.7:
                price = rnd.uniform(0.0001, 5000.0)
            else:
                price = float(np.float32(rnd.uniform(0.01, 3000.0)))
            if rnd.random() < 0.1:
                price = -price
            got = round_nearest(price, step, s_int, e)
            want = round_price_nearest_step(price, step)
            assert got == want and math.copysign(1, got) == math.copysign(1, want), (price, step)
    for price in (np.nan, np.inf, -np.inf, 0.0, -0.0):
        got = round_nearest(price, 0.01, 1, 2)
        want = round_price_nearest_step(price, 0.01)
        assert got == want or (np.isnan(got) and np.isnan(want))


def _bits(x: float) -> bytes:
    return np.float64(x).tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_npsum_sparse_is_npsum_bit_for_bit(seed: int) -> None:
    """The sparse pairwise sum equals npsum of the dense buffer (signed zeros in the gaps,
    cancellations, infinities, wide magnitudes) at sizes around the 8, 128 and 8192 edges."""
    from photontest.engine.core.numerics import npsum, npsum_sparse

    rng = np.random.default_rng(seed)
    sizes = [0, 1, 7, 8, 9, 15, 16, 127, 128, 129, 255, 256, 257, 1000, 8191, 8192, 8193,
             16384, 16385, 30704, 40000]
    for n in sizes:
        for density in (0.0, 0.001, 0.01, 0.2, 1.0):
            dense = np.where(rng.random(n) < 0.5, 0.0, -0.0)  # signed zeros in the gaps
            hit = rng.random(n) < density
            k = int(hit.sum())
            vals = rng.standard_normal(k) * 10.0 ** rng.integers(-12, 12, k)
            if k > 3 and seed % 2:
                vals[1] = -vals[0]  # an exact cancellation
                vals[-1] = np.inf if seed % 3 == 0 else vals[-1]
            dense[hit] = vals
            pos = np.flatnonzero(hit).astype(np.int64)
            want = npsum(dense, n)
            got = npsum_sparse(pos, vals.astype(np.float64), k, n)
            assert _bits(got) == _bits(want) or (np.isnan(got) and np.isnan(want)), (n, density, got, want)
            assert _bits(want) == _bits(float(np.add.reduce(dense[:n]))) or np.isnan(want)
