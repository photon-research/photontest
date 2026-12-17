from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.expr_eval import BarContext, _SCALAR_FUNCTIONS, eval_scalar
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from photontest.engine.indicators import compute_indicators


CASE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "native_first_class": {"expression": "RSI(14)", "uses_sector": False},
    "external_backed": {"expression": "ta.rsi(14)", "uses_sector": False},
    "external_multi_output_field": {"expression": "ta.kc(20, 1.5).upper", "uses_sector": False},
    "external_volume_dependent": {"expression": "ta.cmf(14)", "uses_sector": False},
    "cross_sectional": {"expression": "#rank(ta.rsi(14))", "uses_sector": False},
}

DEFAULT_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "name": "daily_baseline",
        "bars": 252,
        "symbols": 64,
        "repeats": 5,
        "cases": (
            "native_first_class",
            "external_backed",
            "external_multi_output_field",
            "external_volume_dependent",
            "cross_sectional",
            "restricted_live_reject",
        ),
    },
    {
        "name": "daily_scaled",
        "bars": 756,
        "symbols": 128,
        "repeats": 3,
        "cases": (
            "native_first_class",
            "external_backed",
            "external_multi_output_field",
            "external_volume_dependent",
            "cross_sectional",
            "restricted_live_reject",
        ),
    },
)

_LIBRARY_MODULE: Any | None = None


def _library_module() -> Any:
    global _LIBRARY_MODULE
    if _LIBRARY_MODULE is None:
        _LIBRARY_MODULE = importlib.import_module("photontest.engine.library")
    return _LIBRARY_MODULE


def _build_df(*, bars: int, symbols: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=bars, freq="D")
    symbol_names = [f"SYM{i:03d}" for i in range(symbols)]
    base = 100.0 + rng.normal(0.0, 1.0, size=(bars, symbols)).cumsum(axis=0)
    open_ = base + rng.normal(0.0, 0.25, size=(bars, symbols))
    close = base + rng.normal(0.0, 0.25, size=(bars, symbols))
    high = np.maximum(open_, close) + rng.uniform(0.1, 1.0, size=(bars, symbols))
    low = np.minimum(open_, close) - rng.uniform(0.1, 1.0, size=(bars, symbols))
    volume = rng.integers(10_000, 500_000, size=(bars, symbols)).astype(np.float64)
    rows: list[dict[str, object]] = []
    for col_idx, symbol in enumerate(symbol_names):
        for row_idx, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "O": float(open_[row_idx, col_idx]),
                    "H": float(high[row_idx, col_idx]),
                    "L": float(low[row_idx, col_idx]),
                    "C": float(close[row_idx, col_idx]),
                    "V": float(volume[row_idx, col_idx]),
                }
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _build_sector_matrix(*, bars: int, symbols: int) -> np.ndarray:
    sector_codes = np.arange(symbols, dtype=np.int32) % max(4, min(12, symbols))
    return np.tile(sector_codes, (bars, 1))


def _run_case(cache: SharedDataCache, expr: str, *, sector: np.ndarray | None, repeats: int) -> dict[str, object]:
    library_module = _library_module()
    requests, parsed, classifications = library_module.preprocess_library({"x": expr})
    base = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    if sector is not None:
        base["sector"] = sector

    def _evaluate_once() -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        run_base = dict(base)
        run_base.update(compute_indicators(cache, requests))
        out = library_module.resolve_library(
            {"x": expr},
            run_base,
            symbols=cache.symbols,
            parsed_asts=parsed,
            classifications=classifications,
            dtype=np.float64,
        )
        return out, tuple(int(v) for v in out["x"].shape)

    # Warm shared caches and parser/classification paths so budget numbers reflect steady-state behavior.
    _evaluate_once()

    timings_ms: list[float] = []
    last_shape: tuple[int, int] | None = None
    for _ in range(repeats):
        start = time.perf_counter()
        _out, last_shape = _evaluate_once()
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "expression": expr,
        "mean_ms": round(float(np.mean(timings_ms)), 3),
        "best_ms": round(float(np.min(timings_ms)), 3),
        "shape": last_shape,
    }


def _run_restricted_reject_case(*, repeats: int) -> dict[str, object]:
    timings_ms: list[float] = []
    node = parse_expression("UntilTrue(cond, 5)")
    cond = np.asarray([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    last_message = ""

    def _evaluate_once() -> str:
        ctx = BarContext(
            data={"cond": 0.0},
            functions=_SCALAR_FUNCTIONS,
            data_arrays={"cond": cond},
            bar=0,
            metadata={"live_mode": True},
        )
        try:
            eval_scalar(node, ctx)
        except Exception as exc:
            return str(exc)
        raise RuntimeError("UntilTrue live-mode benchmark did not reject as expected")

    last_message = _evaluate_once()
    for _ in range(repeats):
        start = time.perf_counter()
        last_message = _evaluate_once()
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "expression": "UntilTrue(cond, 5) [live reject]",
        "mean_ms": round(float(np.mean(timings_ms)), 3),
        "best_ms": round(float(np.min(timings_ms)), 3),
        "shape": None,
        "message_contains": last_message,
    }


def _run_benchmark_profile(*, name: str, bars: int, symbols: int, seed: int, repeats: int, case_keys: tuple[str, ...]) -> dict[str, object]:
    df = _build_df(bars=bars, symbols=symbols, seed=seed)
    cache = SharedDataCache.from_df(df, dtype="float32")
    results: dict[str, dict[str, object]] = {}
    for case_key in case_keys:
        if case_key == "restricted_live_reject":
            results[case_key] = _run_restricted_reject_case(repeats=repeats)
            continue
        case = CASE_DEFINITIONS[case_key]
        results[case_key] = _run_case(
            cache,
            str(case["expression"]),
            sector=_build_sector_matrix(bars=bars, symbols=symbols) if bool(case.get("uses_sector")) else None,
            repeats=repeats,
        )

    return {
        "name": name,
        "bars": bars,
        "symbols": symbols,
        "seed": seed,
        "repeats": repeats,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure representative DSL surface timings.")
    parser.add_argument("--bars", type=int)
    parser.add_argument("--symbols", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()

    if args.bars is not None or args.symbols is not None or args.repeats is not None:
        if args.bars is None or args.symbols is None:
            raise ValueError("--bars and --symbols must be provided together when running a custom profile")
        repeats = args.repeats if args.repeats is not None else 5
        benchmarks = [
            _run_benchmark_profile(
                name="custom",
                bars=args.bars,
                symbols=args.symbols,
                seed=args.seed,
                repeats=repeats,
                case_keys=(
                    "native_first_class",
                    "external_backed",
                    "external_multi_output_field",
                    "external_volume_dependent",
                    "cross_sectional",
                    "restricted_live_reject",
                ),
            )
        ]
    else:
        benchmarks = [
            _run_benchmark_profile(
                name=str(profile["name"]),
                bars=int(profile["bars"]),
                symbols=int(profile["symbols"]),
                seed=args.seed,
                repeats=int(profile["repeats"]),
                case_keys=tuple(profile["cases"]),
            )
            for profile in DEFAULT_BENCHMARKS
        ]

    payload = {"benchmarks": benchmarks}
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()