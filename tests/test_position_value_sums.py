"""Fast dense position-value sums must equal the NumPy formulas bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.driver_accounting import PositionValueSums, equity_at_px
from photontest.engine.types import SimulationState


def _bits(value: float) -> int:
    return int(np.float64(value).view(np.uint64))


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("shape", [(3, 5), (38, 835), (2, 9000)])
def test_sums_match_numpy_equity_and_position_value_formulas(seed, shape) -> None:
    rng = np.random.default_rng(seed)
    rows, cols = shape
    shares = np.zeros(shape)
    cells = rng.choice(rows * cols, size=min(rows * cols, 1 + seed * 7), replace=False)
    shares.flat[cells] = rng.standard_normal(len(cells)) * 10 ** rng.uniform(-3, 6, len(cells))
    if seed % 4 == 0:
        shares = rng.standard_normal(shape) * 1e4
    prices = rng.random(cols) * 10 ** rng.uniform(-4, 5, cols)
    prices[rng.random(cols) < 0.2] = np.nan
    if seed % 3 == 0:
        prices[rng.integers(cols)] = np.inf
        shares.flat[rng.integers(rows * cols)] = -0.0
    if seed % 2:
        prices = prices.astype(np.float32)
    sides = rng.choice(np.array([-1, 0, 1], dtype=np.int32), rows)
    side_rows = (
        np.broadcast_to(sides[:, None].astype(np.int8), shape).copy()
        if seed % 2
        else sides[:, None]
    )
    point_value = [1.0, 50.0, 0.1][seed % 3]
    state = SimulationState.__new__(SimulationState)
    state.shares = shares
    state.cash = np.array([1234.5])

    sums = PositionValueSums(shape)
    marks = sums.fill(side_rows, shares, prices, point_value)
    longs, shorts = sums.long_short()

    expected_equity = equity_at_px(state, np.asarray(prices), side_rows, point_value=point_value)
    values = side_rows * shares * np.asarray(prices)[None, :] * point_value
    expected_long = float(np.nansum(np.where(values > 0.0, values, 0.0)))
    expected_short = float(np.nansum(np.where(values < 0.0, values, 0.0)))
    with np.errstate(invalid="ignore"):
        equity = float(state.cash[0] + marks * float(point_value))
    assert _bits(equity) == _bits(expected_equity)
    assert _bits(longs) == _bits(expected_long)
    assert _bits(shorts) == _bits(expected_short)
