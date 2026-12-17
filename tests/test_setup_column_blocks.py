"""Indicator builds on column blocks equal the full-width build bit for bit, family by family.

Setup builds strategy-clock indicators on blocks of symbols in parallel
(``build_in_column_blocks``); that is exact only because every family of both builders
is a per-symbol series. Each family below is built at full width and in blocks on data
with missing bars, late listings, a delisting, an empty column, zero volume and a
universe mask; names, dtypes, values, shared arrays and passed-through inputs must agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.indicators import build_in_column_blocks, compute_indicators
from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
from photontest.shared_cache import SharedDataCache
from photontest.indicators_v2 import FLOAT64_FAMILIES


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)
    )


def _cache(seed: int, dtype: str, D: int = 160, N: int = 7, universe: bool = True) -> SharedDataCache:
    rng = np.random.default_rng(seed)
    close = np.exp(np.cumsum(rng.normal(0, 0.02, (D, N)), axis=0)) * 10.0 ** rng.integers(-1, 3, N)
    high = close * (1 + rng.random((D, N)) * 0.02)
    low = close * (1 - rng.random((D, N)) * 0.02)
    open_ = low + (high - low) * rng.random((D, N))
    volume = rng.integers(0, 10**6, (D, N)).astype(float)
    volume[rng.random((D, N)) < 0.05] = 0.0
    arrays = [open_, high, low, close, volume]
    gaps = rng.random((D, N)) < 0.05
    for array in arrays:
        array[gaps] = np.nan
        if N >= 3:
            array[: D // 3, N - 1] = np.nan  # late listing
            array[2 * D // 3 :, N - 2] = np.nan  # delisting
            array[:, N - 3] = np.nan  # never trades
    O, H, L, C, V = (array.astype(dtype) for array in arrays)
    dates = pd.date_range("2024-01-01", periods=D, freq="D")
    symbols = [f"S{j}" for j in range(N)]
    extra = None
    if universe:
        mask = np.isfinite(C) & (rng.random((D, N)) > 0.1)
        extra = {"is_in_universe": mask.astype(dtype)}
    return SharedDataCache(
        O=O, H=H, L=L, C=C, V=V, all_dates=dates, symbols=symbols,
        date_to_row={date: row for row, date in enumerate(dates)},
        symbol_to_col={symbol: col for col, symbol in enumerate(symbols)},
        dtype=dtype, extra_matrices=extra,
    )


def _ta_names() -> set:
    from types import SimpleNamespace

    from photontest.expr_analysis import collect_indicator_requests
    from photontest.tf_resolve import _EXPR_FIELDS

    other = {field: None for field in _EXPR_FIELDS if field != "entry_setup"}
    proxy = SimpleNamespace(entry_setup="(ta.rsi(5) > 50) & (ta.kc(5, 1.5).upper > C)", **other)
    return set(collect_indicator_requests([proxy]).get("ta_names", set()))


FAMILIES = {
    "ma": {3, 20}, "ema": {4}, "rtema": {5}, "rma": {6}, "rsi": {2, 14}, "cci": {5}, "atr": {3, 14},
    "roc": {1, 7}, "lowest": {5}, "highest": {9}, "ma_volume": {20}, "ma_dollar": {10},
    "vol_rank": {8}, "adx": {5, 14}, "lowest_base": {"L": {4}, "C": {7}}, "highest_base": {"H": {6}},
    "sum_base": {"V": {5}}, "sumsq_base": {"C": {5}}, "percentrank_base": {"C": {10}},
    "stddev_base": {"C": {6}}, "variance_base": {"C": {6}}, "esd_base": {"C": {6}},
    "median_base": {"C": {5}}, "hvol": {10}, "natr": {7}, "chaikinvol": {5}, "dctop": {5}, "dcbot": {6},
    "dcmid": {4}, "kc": {(5, 1.5)}, "stderr_base": {"C": {8}}, "kurtosis_base": {"C": {8}},
    "skewness_base": {"C": {8}}, "bb": {(10, 2.0), (8, 1.5)}, "bbtrend": {(5, 10, 2.0)},
    "down_days": {5}, "up_days": {5}, "since_high": {6}, "since_low": {6}, "down_days_in_row": {5},
    "up_days_in_row": {5}, "bbpct": {(10, 2.0)}, "bbwidth": {(10, 2.0)}, "truerange": True,
    "vwma": {5}, "slope_base": {"C": {6}}, "correl_base": {("C", "V"): {8}}, "beta_base": {("C", "H"): {8}},
    "stderr_pair_base": {("C", "H"): {8}}, "spearman_base": {("C", "V"): {8}},
    "rsquared_base": {"C": {8}}, "macd": {(3, 6)}, "macds": {(3, 6, 4)}, "macdh": {(3, 6, 4)},
    "linreg_base": {"C": {6}}, "obv": {5}, "stoc": {(5, 3)}, "wma": {5}, "dema": {4}, "tema": {4},
    "hma": {5}, "kama": {6}, "aema": {5}, "zlema": {5}, "mfi": {6}, "cmf": {6}, "adl": True,
    "athc": True, "ker": {6}, "crsi": {(3, 2, 20)}, "stochrsi": {(8, 8, 3, 3)},
    "supertrend": {(7, 3.0)}, "sar": {(0.02, 0.2)}, "sum": {5}, "stddev": {5}, "willr": {6},
    "cmo": {6}, "tsi": {(13, 7)}, "trix": {(9,)}, "ppo": {(5, 10)}, "uo": {(3, 5, 7)}, "pvt": True,
    "eom": {6}, "vo": {(3, 6)}, "chaikinosc": {(3, 6)}, "percentrank": {10},
}


def _builders():
    # The strategy-clock build (float64 families in float64) and the base build (float32).
    wide = lambda requests: (lambda cache: compute_indicators(cache, requests, dtype=np.float64))
    narrow = lambda requests: (lambda cache: compute_indicators(cache, requests))
    return {"float64": wide, "float32": narrow}


def _compare(build, cache) -> None:
    try:
        full = build(cache)
    except Exception as exc:  # a family the builder refuses must refuse in blocks too
        with use_scheduler(SetupScheduler(2)):
            with pytest.raises(type(exc)):
                build_in_column_blocks(cache, build, matrices=1)
        return
    with use_scheduler(SetupScheduler(2)) as scheduler:  # 7 symbols: 7 one-column blocks
        assert len(scheduler.column_blocks(cache.C.shape[1])) == 7
        blocked = build_in_column_blocks(cache, build, matrices=1)
    assert list(blocked) == list(full)
    inputs = {id(getattr(cache, name)): name for name in "OHLCV"}
    inputs.update({id(value): name for name, value in (cache.extra_matrices or {}).items()})
    for name, value in full.items():
        assert _same(blocked[name], value), name
        if id(value) in inputs:
            assert blocked[name] is value, name
    groups = lambda result: sorted(
        tuple(sorted(name for name in result if result[name] is result[first]))
        for first in result
    )
    assert groups(blocked) == groups(full)


@pytest.mark.parametrize("builder", ["float64", "float32"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_each_family_in_column_blocks_equals_the_full_build(builder: str, family: str) -> None:
    if builder == "float64" and family not in FLOAT64_FAMILIES:
        pytest.skip("float32-only family")
    requests = {family: FAMILIES[family]}
    for seed in (1, 2):
        _compare(_builders()[builder](requests), _cache(seed, builder))


@pytest.mark.parametrize("builder", ["float64", "float32"])
def test_all_families_and_ta_names(builder: str) -> None:
    requests = {**FAMILIES, "ta_names": _ta_names()}
    if builder == "float64":
        requests = {key: value for key, value in requests.items() if key in FLOAT64_FAMILIES}
    assert requests["ta_names"]
    for seed, universe in ((3, True), (4, False)):
        _compare(_builders()[builder](requests), _cache(seed, builder, universe=universe))


@pytest.mark.parametrize("use_available_bars", [True, False])
def test_float64_extrema_in_column_blocks(use_available_bars: bool) -> None:
    requests = {"highest_base": {"H": {1, 3, 40, 500}, "C": {3}}, "lowest_base": {"L": {2, 9}, "C": {7}}}
    cache = _cache(5, "float64")
    _compare(lambda block: compute_indicators(
        block, requests, dtype=np.float64, use_available_bars=use_available_bars,
    ), cache)



@pytest.mark.parametrize("family", ["ma", "roc", "ma_dollar", "atr", "adx", "cci"])
@pytest.mark.parametrize("use_available_bars", [True, False])
@pytest.mark.parametrize("realtest_seed", [True, False])
def test_float64_families_in_column_blocks(family, use_available_bars, realtest_seed) -> None:
    cache = _cache(8, "float64")
    _compare(lambda block: compute_indicators(
        block, {family: {1, 3, 20, 200}}, dtype=np.float64,
        use_available_bars=use_available_bars, adx_use_available_bars=use_available_bars,
        adx_realtest_seed=realtest_seed,
    ), cache)

def test_one_worker_and_one_column_are_the_plain_build() -> None:
    cache = _cache(6, "float64", N=1)
    calls = []

    def build(block):
        calls.append(block)
        return {"x": block.C * 2}

    with use_scheduler(SetupScheduler(4)):
        build_in_column_blocks(cache, build, matrices=1)
    build_in_column_blocks(_cache(6, "float64"), build, matrices=1)
    assert calls[0] is cache and calls[1].C.shape[1] == 7
