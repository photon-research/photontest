"""Review P1-4 (GDC-07): windowed kernels run on each symbol's own bars.

A missing bar on the union calendar must not blank every window that spans
it. After the gap each kernel reads what it reads on the symbol's own bars,
the rule rt_ma already follows.
"""
import numpy as np
import pytest

from photontest import indicators_v2 as v2
from photontest.engine import rt_funcs

D, W = 60, 6
GAPS = [20, 33, 34]


def _series() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    a = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=(D, 2)), axis=0))
    b = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=(D, 2)), axis=0))
    a[GAPS, 1] = np.nan  # column 1 misses three bars; column 0 is gap-free
    b[GAPS, 1] = np.nan
    a[:10, 1] = np.nan  # and lists late
    b[:10, 1] = np.nan
    return a, b


KERNELS = {
    "slope": lambda a, b: v2._slope_2d(a, W, np.float64),
    "linreg": lambda a, b: v2._linreg_2d(a, W, np.float64),
    "wma": lambda a, b: v2._wma_2d(a, W, np.float64),
    "stderr": lambda a, b: v2._stderr_2d(a, W, np.float64),
    "rsquared": lambda a, b: v2._rsquared_2d(a, W, np.float64),
    "correl": lambda a, b: v2._correl_2d(a, b, W, np.float64),
    "beta": lambda a, b: v2._beta_2d(a, b, W, np.float64),
    "spearman": lambda a, b: v2._spearman_2d(a, b, W, np.float64),
    "stderr_pair": lambda a, b: v2._stderr_pair_2d(a, b, W, np.float64),
    "vwma": lambda a, b: v2._vwma_2d(a, b, W, np.float64),
    "engine_beta": lambda a, b: rt_funcs.beta_2d(a, b, window=W),
    "engine_correl": lambda a, b: rt_funcs.correl_2d(a, b, window=W),
    "engine_spearman": lambda a, b: rt_funcs.spearman_2d(a, b, window=W),
    "engine_stderr": lambda a, b: rt_funcs.stderr_2d(a, b, window=W),
    "engine_percentrankn": lambda a, b: rt_funcs.percentrankn_2d(a, pctl=30.0, window=W, physical=a),
    "engine_rankn": lambda a, b: rt_funcs.rankn_2d(a, rank=2.0, window=W, physical=a),
    "percentrank": lambda a, b: v2._percentrank_2d(a, W, np.float64),
    "vol_rank": lambda a, b: v2._vol_rank_2d(b, W, np.float64),
    "v2_median": lambda a, b: v2.roll_median_2d(a, W),
}


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_values_after_a_gap_equal_the_own_bar_computation(name):
    a, b = _series()
    union = KERNELS[name](a, b)
    present = np.isfinite(a[:, 1])
    own = KERNELS[name](a[present][:, [1]], b[present][:, [1]])[:, 0]
    np.testing.assert_array_equal(union[present, 1], own)
    assert np.isnan(union[GAPS, 1]).all()
    assert np.isfinite(union[GAPS[0] + 1 : GAPS[0] + W, 1]).all()  # not blanked


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_gap_free_column_is_unchanged_by_a_gappy_neighbour(name):
    a, b = _series()
    np.testing.assert_array_equal(KERNELS[name](a, b)[:, 0], KERNELS[name](a[:, [0]], b[:, [0]])[:, 0])
