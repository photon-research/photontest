"""Photon indicator engine wrapper (Task 5).

Photon delegates indicator computation to the tiered V2 indicator library
(`photontest.indicators_v2`) for performance and parity.

Tiers (V2 indicator library):
- Tier 1: numba sequential indicators (RSI/ATR/ADX/EMA/...)
- Tier 2: bottleneck rolling ops (SMA/roll_min/roll_max/...)
- Tier 3: numpy derived (ROC/TR/OBV/...)
- Tier 4: pandas-ta-classic, plus the window/statistic kernels (WMA, Slope, Correl, ...)

Universe masking gotchas:
- RealTest computes price-derived indicator history from finite OHLCV even when
  earlier bars were not tradable. `is_in_universe` gates current-bar eligibility;
  it should not erase price history before indicators such as ROC are computed.
- Photon masks final indicator outputs to NaN where `is_in_universe` is false so
  untradable current bars still cannot produce actionable signals.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from typing import Any, Callable

import numpy as np

from photontest.engine.setup_scheduler import SetupTask, current_scheduler, matrix_bytes
from photontest.indicators_v2 import IndicatorCacheV2


def _get_is_in_universe(cache: Any) -> np.ndarray | None:
    uni = getattr(cache, "is_in_universe", None)
    if isinstance(uni, np.ndarray):
        return uni
    extra = getattr(cache, "extra_matrices", None)
    if isinstance(extra, dict):
        uni2 = extra.get("is_in_universe")
        if isinstance(uni2, np.ndarray):
            return uni2
    return None


@dataclass(frozen=True, slots=True)
class _CacheProxy:
    base: Any
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    V: np.ndarray
    is_in_universe: np.ndarray | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


def compute_indicators(
    cache: Any,
    requests: dict,
    use_available_bars: bool = True,
    adx_use_available_bars: bool | None = None,
    adx_realtest_seed: bool = False,
    dtype=np.float32,
    own_bar_ma: bool = False,
    *,
    roc_use_available_bars: bool = False,
) -> dict[str, np.ndarray]:
    """Compute indicator matrices for Photon.

    Returns a dict of (D,N) float32 arrays keyed by the names the compiler looks
    up (float64 with ``dtype=np.float64``, for ``FLOAT64_FAMILIES`` only); only
    the requested families are built.
    Always includes `is_in_universe` when available on the input cache.
    Photon keeps full-Wilder ADX warmup unless its dedicated compatibility
    option explicitly enables available-bar seeding.
    """
    uni = _get_is_in_universe(cache)
    if isinstance(uni, np.ndarray):
        O = cache.O
        H = cache.H
        L = cache.L
        C = cache.C
        V = cache.V
        cache_for_ind = _CacheProxy(cache, O=O, H=H, L=L, C=C, V=V, is_in_universe=uni)
    else:
        cache_for_ind = cache
    resolved_adx_use_available_bars = (
        False if adx_use_available_bars is None else bool(adx_use_available_bars)
    )
    ind = IndicatorCacheV2.from_cache(
        cache_for_ind,
        requests,
        use_available_bars=use_available_bars,
        adx_use_available_bars=resolved_adx_use_available_bars,
        adx_realtest_seed=adx_realtest_seed,
        dtype=dtype,
        own_bar_ma=own_bar_ma,
        roc_use_available_bars=roc_use_available_bars,
    )
    mats: dict[str, np.ndarray] = dict(ind.matrices)
    if isinstance(uni, np.ndarray):
        for k, v in list(mats.items()):
            if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape == uni.shape:
                mats[k] = np.where(uni, v, np.nan).astype(dtype, copy=False)
        mats["is_in_universe"] = uni
    return mats


_INPUT_FIELDS = ("O", "H", "L", "C", "V")


@dataclass(frozen=True, slots=True)
class _BlockInput:
    """A block output that is the block's own input matrix (the full cache's is used)."""

    name: str


def _cache_inputs(cache: Any) -> dict[str, np.ndarray]:
    inputs = {name: getattr(cache, name) for name in _INPUT_FIELDS}
    universe = _get_is_in_universe(cache)
    if universe is not None:
        inputs["is_in_universe"] = universe
    return inputs


def _column_cache(cache: Any, columns: slice) -> Any:
    """The cache's columns as a cache: OHLCV and the universe mask, the builders' inputs."""
    symbols = list(cache.symbols)[columns]
    universe = _get_is_in_universe(cache)
    return replace(
        cache,
        **{name: np.ascontiguousarray(getattr(cache, name)[:, columns]) for name in _INPUT_FIELDS},
        symbols=symbols,
        symbol_to_col={symbol: index for index, symbol in enumerate(symbols)},
        extra_matrices=(
            None if universe is None
            else {"is_in_universe": np.ascontiguousarray(universe[:, columns])}
        ),
    )


def _build_block(cache: Any, columns: slice, build: Callable[[Any], dict]) -> dict:
    block = _column_cache(cache, columns)
    inputs = {id(value): name for name, value in _cache_inputs(block).items()}
    built = build(block)
    return {
        name: _BlockInput(inputs[id(value)]) if id(value) in inputs else value
        for name, value in built.items()
    }


def _assemble(name: str, matrix: np.ndarray, values: list[np.ndarray], blocks: list[slice]) -> None:
    for columns, value in zip(blocks, values):
        if value.dtype != matrix.dtype or value.shape != (matrix.shape[0], columns.stop - columns.start):
            raise RuntimeError(f"indicator {name!r} differs in dtype or shape between blocks")
        matrix[:, columns] = value


_THREE_OUTPUT_FAMILIES = frozenset({"adx", "bb", "dctop", "dcbot", "dcmid", "kc"})


def indicator_footprint(requests: dict, *, itemsize: int = 8) -> float:
    """Estimated float64-sized matrices one indicator build holds: its five float64
    inputs, its outputs (one per requested period, three for the band and ADX families,
    ``itemsize`` bytes each) and about eight float64 temporaries (ADX's working set)."""
    outputs = 0
    for family, spec in requests.items():
        count = (
            sum(len(value) for value in spec.values()) if isinstance(spec, dict)
            else len(spec) if isinstance(spec, (set, frozenset, list, tuple)) else int(bool(spec))
        )
        outputs += count * (3 if family in _THREE_OUTPUT_FAMILIES else 1)
    return 5 + outputs * itemsize / 8 + 8


def build_in_column_blocks(
    cache: Any, build: Callable[[Any], dict], *, matrices: float,
) -> dict[str, np.ndarray]:
    """Run an indicator build (cache -> {name: (D, N) matrix}) on column blocks.

    Indicator families are per-symbol series: a block's build equals its columns of
    the full build (tests compare every family of both builders bit for bit). The
    builders read only OHLCV and the universe mask, so a block carries those. Blocks
    are setup tasks with an estimated footprint of ``matrices`` float64 (D, block)
    matrices. The result keeps the first block's name order; names that share one
    array share one assembled array, and an output that is the block's own input is
    the full cache's matrix. With one block (one worker) this is ``build(cache)``.
    """
    scheduler = current_scheduler()
    D, N = cache.C.shape
    blocks = scheduler.column_blocks(N)
    if len(blocks) == 1 or not is_dataclass(cache) or not {"O", "symbols", "extra_matrices"} <= {
        item.name for item in fields(cache)
    }:
        return build(cache)
    parts = scheduler.run([
        SetupTask(partial(_build_block, cache, columns, build),
                  nbytes=matrix_bytes((D, columns.stop - columns.start), np.float64, matrices))
        for columns in blocks
    ])
    names = list(parts[0])
    if any(list(part) != names for part in parts[1:]):
        raise RuntimeError("indicator column blocks built different names")
    full_inputs = _cache_inputs(cache)
    out: dict[str, np.ndarray] = {}
    assembled: dict[int, str] = {}
    copies, first = [], None
    for name in names:
        first = parts[0][name]
        if isinstance(first, _BlockInput):
            out[name] = full_inputs[first.name]
        elif id(first) in assembled:
            out[name] = out[assembled[id(first)]]
        else:
            if not isinstance(first, np.ndarray) or first.shape != (D, blocks[0].stop):
                raise RuntimeError(f"indicator {name!r} is not a per-symbol matrix")
            out[name] = np.empty((D, N), dtype=first.dtype)
            assembled[id(first)] = name
            copies.append(SetupTask(
                partial(_assemble, name, out[name], [part[name] for part in parts], blocks),
                nbytes=out[name].nbytes,
            ))
    # The copies hold the block arrays now; each set is released once its matrix is filled.
    del parts, first
    scheduler.run(copies.pop(0) for _ in range(len(copies)))
    return out


__all__ = ["build_in_column_blocks", "compute_indicators", "indicator_footprint"]
