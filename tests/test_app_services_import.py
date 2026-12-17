import builtins
import importlib
import sys
import warnings


def test_app_services_imports_without_gui():
    # Importing the GUI-independent core must not pull in the optional NiceGUI dependency.
    for mod in list(sys.modules):
        if mod == "nicegui" or mod.startswith("nicegui."):
            del sys.modules[mod]
    importlib.import_module("photontest.app_services")
    importlib.import_module("photontest.app_services.domain.portfolio_config")
    importlib.import_module("photontest.app_services.domain.settings")
    importlib.import_module("photontest.app_services.services.expression_validator")
    importlib.import_module("photontest.app_services.services.reporting")  # was the GUI-coupled module
    importlib.import_module("photontest.app_services.adapters.photontest_adapter")
    loaded = set(sys.modules)
    assert not any(m == "nicegui" or m.startswith("nicegui.") for m in loaded), \
        "app_services pulled in nicegui"


def test_app_services_canonical_exports():
    from photontest.app_services.domain.settings import resolve_metric_key, normalize_metric_aliases
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.expression_validator import validate_expression
    from photontest.app_services.adapters.photontest_adapter import (
        validate_portfolio_config, load_data, build_strategies_from_config, probe_entry_signal_matches,
    )
    assert resolve_metric_key("Max Drawdown") == "MaxDD"
    assert callable(normalize_metric_aliases)
    assert callable(validate_expression)
    assert callable(validate_portfolio_config)
    assert PortfolioConfig is not None and StrategyConfig is not None


def test_missing_source_only_strategy_library_is_silent(monkeypatch):
    portfolio_config = importlib.import_module(
        "photontest.app_services.domain.portfolio_config"
    )
    real_import = builtins.__import__

    def installed_layout_import(name, *args, **kwargs):
        if name == "examples.strategy_library":
            raise ModuleNotFoundError("No module named 'examples'", name="examples")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", installed_layout_import)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        presets = portfolio_config._load_strategy_library_presets()

    assert presets == {}
    assert caught == []


def test_generated_notebook_analytics_imports_resolve():
    import ast
    from photontest.app_services.services.notebook_export import (
        generate_import_snippet, generate_run_snippet,
    )

    for snippet in (generate_run_snippet("test-run"), generate_import_snippet("test-import")):
        imports = [node for node in ast.parse(snippet).body
                   if isinstance(node, ast.ImportFrom)
                   and node.module == "photontest.app_services.services.analytics"]
        for node in imports:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "notebook-imports", "exec"), {})
