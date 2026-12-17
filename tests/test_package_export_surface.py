"""The public package surface is modern-only; the retired engine families are GONE.

Until 2026-07-30 the retired portfolio family was reachable through an explicit
`photontest.legacy` namespace. The V1/V0 retirement removed it outright
(`docs/specs/CLEANUP_PLAN_2026-07-30.md`); this surface test now pins absence and the
tombstone, so the legacy families cannot silently regrow into the public API.
"""
import importlib.util
from pathlib import Path

import pytest

import photontest as pt


def test_root_package_keeps_modern_surface_only():
    assert hasattr(pt, "AdvancedStrategy")
    assert hasattr(pt, "run_backtest_advanced_fast")
    assert hasattr(pt, "SharedDataCache")

    assert not hasattr(pt, "Strategy")
    assert not hasattr(pt, "EnhancedStrategy")
    assert not hasattr(pt, "run_backtest_numba")
    assert not hasattr(pt, "run_backtest_enhanced")
    assert not hasattr(pt, "PortfolioStrategy")
    assert not hasattr(pt, "run_backtest_portfolio")
    assert not hasattr(pt, "CrossStrategyEngine")
    assert not hasattr(pt, "StrategyRegistry")
    assert not hasattr(pt, "MultiStrategyEngine")
    assert not hasattr(pt, "run_backtest_python")
    assert not hasattr(pt, "CustomVariableManager")
    assert not hasattr(pt, "parse_extern_expression")
    assert not hasattr(pt, "CustomIndicatorRegistry")
    assert not hasattr(pt, "evaluate_expression_with_if_functions")


def test_the_legacy_namespace_is_gone():
    assert importlib.util.find_spec("photontest.legacy") is None
    assert importlib.util.find_spec("photontest.engine_advanced") is None
    package_dir = Path(pt.__file__).parent
    assert not (package_dir / "engine_python.py").exists()
    assert not (package_dir / "python_checkpoint.py").exists()
    assert importlib.util.find_spec("photontest.shadow_eval") is None
    assert importlib.util.find_spec("photontest.engine_shadow") is None
    assert importlib.util.find_spec("photontest.engine_numba") is None
    assert importlib.util.find_spec("photontest.engine_enhanced") is None
    assert importlib.util.find_spec("photontest.engine_portfolio") is None
    assert importlib.util.find_spec("photontest.portfolio_strategy") is None
    assert importlib.util.find_spec("photontest.cross_strategy") is None


def test_legacy_compile_surfaces_are_absent():
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.enhanced_strategy import EnhancedStrategy
    from photontest.strategy import Strategy

    assert not hasattr(Strategy, "compile")
    assert not hasattr(AdvancedStrategy, "compile_for_advanced_engine")
    assert not hasattr(EnhancedStrategy, "compile_for_enhanced_engine")
    assert not hasattr(Strategy, "_prepare_data")
    assert not hasattr(EnhancedStrategy, "_compile_condition")


def test_the_legacy_eval_stack_is_gone():
    for name in (
        "expression_evaluator", "expression_functions", "offset_syntax",
        "aggregation_functions", "column_mappings", "realtest_syntax",
        "extern_parser", "custom_variables",
    ):
        # A path check, not find_spec: a developer's editable install of another
        # checkout can still resolve the old module name through its finder.
        assert not (Path(pt.__file__).parent / f"{name}.py").exists(), name
    from photontest import fast_compile

    assert not hasattr(fast_compile, "compile_strategy_fast")


def test_the_v0_public_api_is_tombstoned():
    with pytest.raises(AttributeError, match="removed"):
        pt.run_backtest_advanced
