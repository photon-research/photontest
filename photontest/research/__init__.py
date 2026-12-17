# SPDX-License-Identifier: MIT
"""Headless research package with lazy public exports.

The package initializer must stay import-light: spawned optimizer workers import
this package while resolving their initializer, so eager NumPy-importing modules
would run before numeric-thread pinning.
"""
from __future__ import annotations

import importlib

_LAZY_EXPORTS = {
    "Trial": ("optimizer", "Trial"),
    "OptimizeResult": ("optimizer", "OptimizeResult"),
    "optimize": ("optimizer", "optimize"),
    "run_independent_batch": ("optimizer", "run_independent_batch"),
    "purged_kfold_indices": ("cross_validation", "purged_kfold_indices"),
    "WFOWindow": ("walk_forward", "WFOWindow"),
    "WFOResult": ("walk_forward", "WFOResult"),
    "WFOWindowError": ("walk_forward", "WFOWindowError"),
    "walk_forward_optimize": ("walk_forward", "walk_forward_optimize"),
    "CVScoredConfig": ("walk_forward", "CVScoredConfig"),
    "CVOptimizeResult": ("walk_forward", "CVOptimizeResult"),
    "cross_validated_optimize": ("walk_forward", "cross_validated_optimize"),
    "SlippageCalibration": ("calibration", "SlippageCalibration"),
    "realized_slippage_bps": ("calibration", "realized_slippage_bps"),
    "calibrate_slippage": ("calibration", "calibrate_slippage"),
    "OverfitGateResult": ("overfitting_gate", "OverfitGateResult"),
    "overfitting_gate_result": ("overfitting_gate", "overfitting_gate_result"),
    "overfitting_gate_wfo": ("overfitting_gate", "overfitting_gate_wfo"),
    "overfitting_gate_cv": ("overfitting_gate", "overfitting_gate_cv"),
    "serialize_overfit_gate": ("overfitting_gate", "serialize_overfit_gate"),
    "ScanResult": ("scan", "ScanResult"),
    "ScanSort": ("scan", "ScanSort"),
    "ScanSpec": ("scan", "ScanSpec"),
    "run_scan": ("scan", "run_scan"),
    "OptimizationPlan": ("optimizer", "OptimizationPlan"),
    "OptimizationWorkItem": ("optimizer", "OptimizationWorkItem"),
    "freeze_optimization_plan": ("optimizer", "freeze_optimization_plan"),
    "optimize_work_items": ("optimizer", "optimize_work_items"),
    "OptimizationRunIdentity": ("optimization_identity", "OptimizationRunIdentity"),
    "build_optimization_run_identity": ("optimization_identity", "build_optimization_run_identity"),
    "OptimizationJournal": ("optimization_journal", "OptimizationJournal"),
}

_LAZY_SUBMODULES = frozenset({
    "optimizer", "cross_validation", "walk_forward", "calibration",
    "overfitting_gate", "types", "search", "reality_check", "provenance",
    "reporting", "trial_registry", "experiment_registry", "monte_carlo",
    "sensitivity", "next_session_orders", "scan", "optimization_identity",
    "optimization_journal", "book_stream",
})

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(importlib.import_module(f".{module_name}", __name__), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBMODULES)
