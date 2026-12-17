from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from photontest.feature_providers import FeatureProviderDefinition


def _quality_matrix(
    matrices: Mapping[str, np.ndarray], *, multiplier: float = 1.0
) -> np.ndarray:
    close_matrix = np.asarray(matrices["C"], dtype=np.float32)
    baseline = close_matrix[0:1, :]
    return ((close_matrix - baseline) * float(multiplier)).astype(
        np.float32, copy=False
    )


def build_quality_provider(
    config: Mapping[str, Any] | None = None,
) -> FeatureProviderDefinition:
    cfg = dict(config or {})
    multiplier = float(cfg.get("multiplier", 1.0))
    live_support = str(cfg.get("live_support", "supported") or "supported")
    history_bars_required = int(cfg.get("history_bars_required", 3))

    def compute(cache, matrices, context):
        return {"quality_gate": _quality_matrix(matrices, multiplier=multiplier)}

    return FeatureProviderDefinition(
        name="quality_provider",
        outputs=("quality_gate",),
        live_support=live_support,
        history_bars_required=history_bars_required,
        external_dependencies=tuple(
            str(item) for item in cfg.get("external_dependencies", [])
        ),
        compute=compute,
    )


def build_quality_twice_provider(
    config: Mapping[str, Any] | None = None,
) -> FeatureProviderDefinition:
    def compute(cache, matrices, context):
        quality_gate = np.asarray(matrices["quality_gate"], dtype=np.float32)
        return {
            "quality_gate_twice": (quality_gate * 2.0).astype(np.float32, copy=False)
        }

    return FeatureProviderDefinition(
        name="quality_twice_provider",
        outputs=("quality_gate_twice",),
        live_support="supported",
        history_bars_required=int((config or {}).get("history_bars_required", 0)),
        compute=compute,
    )


def build_backtest_only_provider(
    config: Mapping[str, Any] | None = None,
) -> FeatureProviderDefinition:
    def compute(cache, matrices, context):
        return {"quality_gate": _quality_matrix(matrices, multiplier=1.0)}

    return FeatureProviderDefinition(
        name="backtest_only_provider",
        outputs=("quality_gate",),
        live_support="backtest_only",
        history_bars_required=int((config or {}).get("history_bars_required", 1)),
        compute=compute,
    )


def build_universe_echo_provider(
    config: Mapping[str, Any] | None = None,
) -> FeatureProviderDefinition:
    del config

    def compute(cache, matrices, context):
        del cache, context
        return {"universe_echo": np.asarray(matrices["is_in_universe"], dtype=bool)}

    return FeatureProviderDefinition(
        name="universe_echo_provider",
        outputs=("universe_echo",),
        live_support="supported",
        compute=compute,
    )


def legacy_quality_matrix(cache, matrices):
    return {"legacy_quality_gate": _quality_matrix(matrices, multiplier=1.0)}
