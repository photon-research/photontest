"""Rehome move: photontest.research.* must import the pure kernels with the canonical surface."""
import importlib

import pytest


def test_research_package_imports():
    pkg = importlib.import_module("photontest.research")
    assert pkg.__doc__ is not None


def test_core_kernels_import_from_new_home():
    # The five always-present kernels.
    from photontest.research.optimizer import optimize, Trial, OptimizeResult
    from photontest.research.cross_validation import purged_kfold_indices
    from photontest.research.walk_forward import (
        walk_forward_optimize, cross_validated_optimize, WFOResult,
    )
    from photontest.research.calibration import calibrate_slippage, realized_slippage_bps
    from photontest.research.portfolio_adapter import (
        optimize_portfolio, walk_forward_optimize_portfolio,
        validate_param_space, serialize_optimize_result, serialize_wfo_result,
    )
    assert callable(optimize) and callable(purged_kfold_indices)
    assert callable(walk_forward_optimize) and callable(cross_validated_optimize)
    assert callable(optimize_portfolio) and callable(validate_param_space)
    assert Trial is not None and OptimizeResult is not None and WFOResult is not None


def test_canonical_registry_and_gate_modules_if_present():
    # These land via research-core-p0 / research-photondesk BEFORE this plan runs. If present in
    # the new home, assert the CROSS-PLAN canonical names (no shared registry.py; dual-API gate fn).
    import importlib.util as iu

    def _present(name: str) -> bool:
        return iu.find_spec(name) is not None

    if _present("photontest.research.trial_registry"):
        from photontest.research.trial_registry import TrialRegistry  # honest-N, core-p0
        assert TrialRegistry is not None
    if _present("photontest.research.experiment_registry"):
        from photontest.research.experiment_registry import ExperimentRegistry  # leaderboard, photondesk
        assert ExperimentRegistry is not None
    if _present("photontest.research.overfitting_gate"):
        from photontest.research.overfitting_gate import overfitting_gate_result  # pure dual-API fn
        assert callable(overfitting_gate_result)
    # There must be NO merged registry.py (cross-plan decision: two separate modules).
    assert not _present("photontest.research.registry"), \
        "photontest/research must not contain a merged registry.py (use trial_registry + experiment_registry)"
