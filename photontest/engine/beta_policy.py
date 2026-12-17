"""Pure benchmark-beta policy validation, calculation, and exposure math."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


BETA_POLICY_SCHEMA = "photontest.beta-policy.v1"


@dataclass(frozen=True)
class BetaPolicy:
    benchmark: str
    lookback: int = 126
    min_periods: int = 63
    min_net_beta_exposure: float | None = None
    max_net_beta_exposure: float | None = None
    max_gross_beta_exposure: float | None = None
    overrides: tuple[tuple[str, float], ...] = ()

    @property
    def override_map(self) -> dict[str, float]:
        return dict(self.overrides)


@dataclass(frozen=True)
class BetaCalculation:
    policy: BetaPolicy
    symbols: tuple[str, ...]
    dates: tuple[Any, ...]
    values: np.ndarray
    sources: np.ndarray

    def row_for_decision(
        self,
        decision_index: int,
        *,
        execution_boundary: str,
        post_close: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, Any | None]:
        boundary = str(execution_boundary or "next_open").strip().lower()
        row = int(decision_index)
        if boundary == "this_close" and not post_close:
            row -= 1
        if row < 0 or row >= len(self.dates):
            return (
                np.full(len(self.symbols), np.nan, dtype=np.float64),
                np.full(len(self.symbols), "missing", dtype=object),
                None,
            )
        return self.values[row], self.sources[row], self.dates[row]


def _normalized_symbol(value: object) -> str:
    symbol = str(value or "").strip().upper()
    if not symbol:
        raise ValueError("beta_policy benchmark and override symbols must be non-empty")
    return symbol


def normalize_beta_policy(raw: Mapping[str, Any] | BetaPolicy) -> BetaPolicy:
    if isinstance(raw, BetaPolicy):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("beta_policy must be a mapping")
    allowed = {
        "benchmark",
        "lookback",
        "min_periods",
        "min_net_beta_exposure",
        "max_net_beta_exposure",
        "max_gross_beta_exposure",
        "overrides",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"beta_policy has unknown key(s): {unknown}")
    benchmark = _normalized_symbol(raw.get("benchmark"))
    try:
        lookback = int(raw.get("lookback", 126))
        min_periods = int(raw.get("min_periods", math.ceil(lookback / 2)))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("beta_policy lookback and min_periods must be integers") from exc
    if lookback < 2:
        raise ValueError("beta_policy lookback must be at least 2")
    if min_periods < 2 or min_periods > lookback:
        raise ValueError("beta_policy min_periods must be between 2 and lookback")

    bounds: dict[str, float | None] = {}
    for key in (
        "min_net_beta_exposure",
        "max_net_beta_exposure",
        "max_gross_beta_exposure",
    ):
        value = raw.get(key)
        if value is None:
            bounds[key] = None
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"beta_policy {key} must be finite") from exc
        if not math.isfinite(number):
            raise ValueError(f"beta_policy {key} must be finite")
        if key == "max_gross_beta_exposure" and number < 0.0:
            raise ValueError("beta_policy max_gross_beta_exposure must be non-negative")
        bounds[key] = number
    if all(value is None for value in bounds.values()):
        raise ValueError("beta_policy requires at least one beta-exposure bound")
    if (
        bounds["min_net_beta_exposure"] is not None
        and bounds["max_net_beta_exposure"] is not None
        and bounds["min_net_beta_exposure"] > bounds["max_net_beta_exposure"]
    ):
        raise ValueError(
            "beta_policy min_net_beta_exposure cannot exceed max_net_beta_exposure"
        )

    raw_overrides = raw.get("overrides") or {}
    if not isinstance(raw_overrides, Mapping):
        raise TypeError("beta_policy overrides must be a mapping")
    overrides: list[tuple[str, float]] = []
    seen: set[str] = set()
    for raw_symbol, raw_value in raw_overrides.items():
        symbol = _normalized_symbol(raw_symbol)
        if symbol in seen:
            raise ValueError(f"beta_policy duplicate override for {symbol}")
        seen.add(symbol)
        if symbol == benchmark:
            raise ValueError("beta_policy cannot override its benchmark")
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"beta_policy override for {symbol} must be finite") from exc
        if not math.isfinite(value):
            raise ValueError(f"beta_policy override for {symbol} must be finite")
        overrides.append((symbol, value))

    return BetaPolicy(
        benchmark=benchmark,
        lookback=lookback,
        min_periods=min_periods,
        overrides=tuple(sorted(overrides)),
        **bounds,
    )


def beta_policy_dict(policy: Mapping[str, Any] | BetaPolicy) -> dict[str, Any]:
    normalized = normalize_beta_policy(policy)
    result: dict[str, Any] = {
        "benchmark": normalized.benchmark,
        "lookback": normalized.lookback,
        "min_periods": normalized.min_periods,
    }
    for key in (
        "min_net_beta_exposure",
        "max_net_beta_exposure",
        "max_gross_beta_exposure",
    ):
        value = getattr(normalized, key)
        if value is not None:
            result[key] = value
    if normalized.overrides:
        result["overrides"] = normalized.override_map
    return result


def calculate_beta_policy(
    closes: np.ndarray,
    *,
    symbols: Sequence[str],
    dates: Sequence[Any],
    policy: Mapping[str, Any] | BetaPolicy,
) -> BetaCalculation:
    normalized = normalize_beta_policy(policy)
    close_values = np.asarray(closes, dtype=np.float64)
    symbol_names = tuple(_normalized_symbol(symbol) for symbol in symbols)
    if close_values.ndim != 2 or close_values.shape != (len(dates), len(symbol_names)):
        raise ValueError("beta_policy closes must have shape (dates, symbols)")
    if len(set(symbol_names)) != len(symbol_names):
        raise ValueError("beta_policy symbols must be unique after normalization")
    try:
        benchmark_index = symbol_names.index(normalized.benchmark)
    except ValueError as exc:
        raise ValueError(
            f"beta_policy benchmark {normalized.benchmark!r} is absent from supplied data"
        ) from exc

    valid_closes = np.isfinite(close_values) & (close_values > 0.0)
    incompatible_rows = (
        ~valid_closes[:, benchmark_index]
        & np.any(valid_closes, axis=1)
    )
    if np.any(incompatible_rows):
        first = int(np.flatnonzero(incompatible_rows)[0])
        raise ValueError(
            "beta_policy unsupported calendar or stale benchmark observation: "
            f"{normalized.benchmark} is missing while constrained instruments trade "
            f"at {dates[first]!r}"
        )

    returns = np.full_like(close_values, np.nan, dtype=np.float64)
    valid_prices = (
        np.isfinite(close_values[1:])
        & np.isfinite(close_values[:-1])
        & (close_values[:-1] > 0.0)
    )
    returns[1:][valid_prices] = (
        close_values[1:][valid_prices] / close_values[:-1][valid_prices] - 1.0
    )
    benchmark_returns = returns[:, benchmark_index]
    values = np.full_like(close_values, np.nan, dtype=np.float64)
    sources = np.full(close_values.shape, "missing", dtype=object)
    override_map = normalized.override_map

    benchmark_matrix = benchmark_returns[:, None]
    paired = np.isfinite(returns) & np.isfinite(benchmark_matrix)

    def rolling_sum(array: np.ndarray) -> np.ndarray:
        prefix = np.vstack(
            [np.zeros((1, array.shape[1]), dtype=np.float64), np.cumsum(array, axis=0)]
        )
        end = prefix[1:]
        start_indices = np.maximum(
            np.arange(array.shape[0]) + 1 - normalized.lookback, 0
        )
        return end - prefix[start_indices]

    count = rolling_sum(paired.astype(np.float64))
    x = np.where(paired, returns, 0.0)
    y = np.where(paired, benchmark_matrix, 0.0)
    sum_x = rolling_sum(x)
    sum_y = rolling_sum(y)
    numerator = rolling_sum(x * y) - np.divide(
        sum_x * sum_y, count, out=np.zeros_like(sum_x), where=count > 0.0
    )
    denominator = rolling_sum(y * y) - np.divide(
        sum_y * sum_y, count, out=np.zeros_like(sum_y), where=count > 0.0
    )
    rolling_beta = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=(count >= normalized.min_periods) & (denominator > 0.0),
    )
    # A rolling estimate is usable only on a row where the asset and benchmark
    # both contributed a fresh return. This prevents a prior estimate from being
    # silently carried onto an instrument-only session.
    rolling_valid = np.isfinite(rolling_beta) & paired
    rolling_valid[:, benchmark_index] = False
    for symbol in override_map:
        if symbol in symbol_names:
            rolling_valid[:, symbol_names.index(symbol)] = False
    values[rolling_valid] = rolling_beta[rolling_valid]
    sources[rolling_valid] = "rolling"

    benchmark_valid = np.isfinite(benchmark_returns)
    values[benchmark_valid, benchmark_index] = 1.0
    sources[benchmark_valid, benchmark_index] = "benchmark"
    for symbol, override in override_map.items():
        if symbol not in symbol_names:
            continue
        column = symbol_names.index(symbol)
        valid = paired[:, column]
        values[valid, column] = override
        sources[valid, column] = "override"

    values.setflags(write=False)
    sources.setflags(write=False)
    return BetaCalculation(
        policy=normalized,
        symbols=symbol_names,
        dates=tuple(dates),
        values=values,
        sources=sources,
    )


def beta_exposure(
    weights: Sequence[float], betas: Sequence[float], held: Sequence[bool] | None = None
) -> tuple[float, float, float]:
    """(net, gross, unknown weight) of a book. ``held`` marks the symbols with a position: a
    held symbol whose weight is not finite (no valuation price) has an unknown beta exposure
    of unknown size, so the unknown weight is NaN (BETA-3), which beta_capacity_scale treats
    as unknown exposure present."""
    weight_values = np.asarray(weights, dtype=np.float64)
    beta_values = np.asarray(betas, dtype=np.float64)
    if weight_values.shape != beta_values.shape:
        raise ValueError("weights and betas must have the same shape")
    known = np.isfinite(weight_values) & np.isfinite(beta_values)
    contributions = weight_values[known] * beta_values[known]
    unknown_notional = float(np.sum(np.abs(weight_values[np.isfinite(weight_values) & ~np.isfinite(beta_values)])))
    if held is not None and bool(np.any(np.asarray(held, dtype=np.bool_) & ~np.isfinite(weight_values))):
        unknown_notional = float("nan")
    return (
        float(np.sum(contributions)),
        float(np.sum(np.abs(contributions))),
        unknown_notional,
    )


def distance_from_interval(
    value: float, minimum: float | None, maximum: float | None
) -> float:
    if minimum is not None and value < minimum:
        return float(minimum - value)
    if maximum is not None and value > maximum:
        return float(value - maximum)
    return 0.0


def beta_capacity_scale(
    *,
    current_net: float,
    current_gross: float,
    net_delta: float,
    gross_delta: float,
    unknown_notional: float,
    min_net: float | None,
    max_net: float | None,
    max_gross: float | None,
) -> float:
    """Largest [0, 1] candidate scale allowed by benchmark-beta capacity."""
    net_after = current_net + net_delta
    gross_after = current_gross + gross_delta
    full_allowed = True
    if max_gross is not None and gross_after > max_gross + 1e-12:
        full_allowed = current_gross > max_gross + 1e-12 and gross_after <= current_gross + 1e-12
    if full_allowed and max_net is not None and net_after > max_net + 1e-12:
        full_allowed = current_net > max_net + 1e-12 and net_after <= current_net + 1e-12
    if full_allowed and min_net is not None and net_after < min_net - 1e-12:
        full_allowed = current_net < min_net - 1e-12 and net_after >= current_net - 1e-12
    unknown_present = not unknown_notional <= 1e-12  # BETA-3: NaN is unknown exposure present
    if full_allowed and unknown_present:
        full_allowed = (
            gross_after <= current_gross + 1e-12
            and distance_from_interval(net_after, min_net, max_net)
            <= distance_from_interval(current_net, min_net, max_net) + 1e-12
        )
    if full_allowed:
        return 1.0

    scale = 1.0

    def apply_maximum(before: float, delta: float, bound: float | None) -> None:
        nonlocal scale
        if bound is None or delta <= 0.0:
            return
        if before > bound + 1e-12:
            scale = 0.0
        else:
            scale = min(scale, max(0.0, (bound - before) / delta))

    def apply_minimum(before: float, delta: float, bound: float | None) -> None:
        nonlocal scale
        if bound is None or delta >= 0.0:
            return
        if before < bound - 1e-12:
            scale = 0.0
        else:
            scale = min(scale, max(0.0, (before - bound) / -delta))

    apply_maximum(current_gross, gross_delta, max_gross)
    apply_maximum(current_net, net_delta, max_net)
    apply_minimum(current_net, net_delta, min_net)

    if unknown_present:
        apply_maximum(current_gross, gross_delta, current_gross)
        current_distance = distance_from_interval(current_net, min_net, max_net)
        expanded_min = (
            min_net - current_distance if min_net is not None else None
        )
        expanded_max = (
            max_net + current_distance if max_net is not None else None
        )
        apply_maximum(current_net, net_delta, expanded_max)
        apply_minimum(current_net, net_delta, expanded_min)

    return 0.0 if scale <= 1e-10 else min(1.0, scale)
