from types import SimpleNamespace

import numpy as np

from photontest.python_strategy import PythonParameter, PythonStrategy
from photontest.python_strategy_registry import (
    PythonStrategyRegistry,
    discover_python_strategies,
)


class DiscoveredStrategy(PythonStrategy):
    strategy_id = "tests.discovered"
    strategy_version = "1"
    parameter_schema = {
        "enabled": PythonParameter(bool, True, description="Enable entries"),
        "period": PythonParameter(int, 3, minimum=1),
    }

    def compile_entries(self, cache):
        return np.zeros_like(cache.C, dtype=bool)


class DuplicateStrategy(DiscoveredStrategy):
    pass


class FakeEntryPoint:
    name = "discovered"
    dist = SimpleNamespace(name="photon-plugin-fixture", version="1.2.3")

    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error

    def load(self):
        if self.error:
            raise self.error
        return self.value


def test_entry_point_discovery_uses_existing_registry_and_records_identity() -> None:
    registry = PythonStrategyRegistry()
    result = discover_python_strategies(
        registry=registry,
        entry_points=[FakeEntryPoint(DiscoveredStrategy)],
    )
    assert result["loaded_strategy_ids"] == ["tests.discovered"]
    strategy = registry.catalog_with_discovery()[0]
    assert strategy["discovery"]["distribution"] == "photon-plugin-fixture"
    assert strategy["discovery"]["distribution_version"] == "1.2.3"
    assert strategy["discovery"]["module"] == __name__
    assert len(strategy["discovery"]["code_sha256"]) == 64
    assert strategy["parameter_schema"]["enabled"]["ui_control"] == "checkbox"
    assert strategy["parameter_schema"]["period"]["ui_control"] == "input"


def test_duplicate_and_import_errors_are_isolated_and_secret_redacted() -> None:
    registry = PythonStrategyRegistry()
    secret = "API_KEY=must-not-leak"
    result = discover_python_strategies(
        registry=registry,
        entry_points=[
            FakeEntryPoint(DiscoveredStrategy),
            FakeEntryPoint(DuplicateStrategy),
            FakeEntryPoint(error=RuntimeError(secret)),
        ],
    )
    assert registry.ids() == ("tests.discovered",)
    assert [item["error_type"] for item in result["load_errors"]] == [
        "PythonStrategyContractError",
        "RuntimeError",
    ]
    assert secret not in str(result)


def test_project_module_discovery_requires_configured_roots() -> None:
    registry = PythonStrategyRegistry()
    result = discover_python_strategies(
        registry=registry,
        entry_points=[],
        project_modules=["tests.test_python_strategy_discovery"],
        allowed_project_roots=[],
    )
    assert result["load_errors"] == [
        {
            "source": "project_module",
            "target": "tests.test_python_strategy_discovery",
            "error_type": "PythonStrategyContractError",
            "message": "trusted project roots are required",
        }
    ]
