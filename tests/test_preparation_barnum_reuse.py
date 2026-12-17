from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from photontest.tf_resolve import evaluate_tf_expressions


@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_barnum_reuses_only_identical_producer_input(monkeypatch, workers, dtype):
    dates = pd.date_range('2025-01-01', periods=5)
    frame = pd.DataFrame(
        {name: np.arange(1., 11.) for name in ('O', 'H', 'L', 'C', 'V')},
        index=pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'symbol']),
    )
    cache = SharedDataCache.from_df(frame, dtype=dtype)
    cache.C[[0, 2], 1] = np.nan
    cache.C[3, 0] = np.inf
    present = np.isfinite(cache.C)
    expected = np.where(present, np.cumsum(present, axis=0), np.nan).astype(dtype)
    original = np.cumsum
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, 'cumsum', count)
    scratch = {}

    def evaluate(producer, reuse, *, clock=None, computation_dtype=dtype):
        return evaluate_tf_expressions(
            frame, {'bars': parse_expression('BarNum'), 'alias': parse_expression('bar_num')},
            ['A', 'B'], dtype=computation_dtype, prebuilt_cache=producer, strict=True,
            _bar_num_cache=reuse, _session_cache_scope=clock,
        )

    with use_scheduler(SetupScheduler(workers)):
        first = evaluate(cache, scratch)
        builds = len(calls)
        assert builds > 0
        for extra in (np.zeros(cache.C.shape), np.ones(cache.C.shape)):
            reused = evaluate(cache.with_extra({'Extra': extra}), scratch)
            assert len(calls) == builds
            for key in first:
                assert reused[key].dtype == expected.dtype
                assert np.array_equal(reused[key], expected, equal_nan=True)
        # A different close matrix, clock, shape, or run must compute its own counts.
        evaluate(replace(cache, C=cache.C.copy()), scratch)
        assert len(calls) > builds
        builds = len(calls)
        evaluate(replace(cache, all_dates=cache.all_dates.copy()), scratch)
        assert len(calls) > builds
        builds = len(calls)
        evaluate(cache, scratch, clock='another_clock')
        assert len(calls) > builds
        builds = len(calls)
        evaluate(cache, scratch, computation_dtype='float64' if dtype == 'float32' else 'float32')
        assert len(calls) > builds
        builds = len(calls)
        shortened = replace(cache, **{name: getattr(cache, name)[:-1] for name in ('O', 'H', 'L', 'C', 'V')},
                            all_dates=cache.all_dates[:-1])
        evaluate(shortened, scratch)
        assert len(calls) > builds
        builds = len(calls)
        evaluate(cache, {})
        assert len(calls) > builds
    assert np.array_equal(first['bars'], expected, equal_nan=True)
    assert np.array_equal(first['alias'], expected, equal_nan=True)


def test_concurrent_preparations_have_separate_barnum_scratch():
    dates = pd.date_range('2025-01-01', periods=4)
    frame = pd.DataFrame(
        {name: np.arange(1., 5.) for name in ('O', 'H', 'L', 'C', 'V')},
        index=pd.MultiIndex.from_product([dates, ['A']], names=['date', 'symbol']),
    )
    def run(missing):
        cache = SharedDataCache.from_df(frame, dtype='float64')
        cache.C[missing] = np.nan
        scratch = {}
        with use_scheduler(SetupScheduler(2)):
            actual = evaluate_tf_expressions(
                frame, {'bars': parse_expression('BarNum')}, ['A'], dtype='float64',
                prebuilt_cache=cache, _bar_num_cache=scratch, strict=True,
            )['bars']
        present = np.isfinite(cache.C)
        expected = np.where(present, np.cumsum(present, axis=0), np.nan)
        assert np.array_equal(actual, expected, equal_nan=True)
        return scratch
    with ThreadPoolExecutor(2) as pool:
        left, right = list(pool.map(run, [0, 2]))
    assert left is not right
