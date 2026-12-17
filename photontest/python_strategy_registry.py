"""Explicit trusted-local registry shared by library, CLI and PhotonDesk."""
from __future__ import annotations

from collections.abc import Iterable
import hashlib
import importlib
import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any

from .python_strategy import PythonStrategy, PythonStrategyContractError


class PythonStrategyRegistry:
    """One registry for built-ins, installed entry points, and trusted modules."""

    def __init__(self) -> None:
        self._classes: dict[str, type[PythonStrategy]] = {}
        self._provenance: dict[str, dict[str, Any]] = {}
        self._load_errors: list[dict[str, str]] = []

    def register(
        self,
        strategy_class: type[PythonStrategy],
        *,
        provenance: dict[str, Any] | None = None,
    ) -> type[PythonStrategy]:
        if not isinstance(strategy_class, type) or not issubclass(strategy_class, PythonStrategy):
            raise PythonStrategyContractError("registered object must be a PythonStrategy subclass")
        contract = strategy_class.contract()
        strategy_id = contract["strategy_id"]
        existing = self._classes.get(strategy_id)
        if existing is not None and existing is not strategy_class:
            raise PythonStrategyContractError(f"strategy_id '{strategy_id}' is already registered")
        self._classes[strategy_id] = strategy_class
        self._provenance[strategy_id] = dict(provenance or _class_provenance(strategy_class))
        return strategy_class

    def create(self, strategy_id: str, parameters: dict[str, Any] | None = None) -> PythonStrategy:
        try:
            strategy_class = self._classes[strategy_id]
        except KeyError as exc:
            raise PythonStrategyContractError(f"Python strategy '{strategy_id}' is not registered") from exc
        return strategy_class(**dict(parameters or {}))

    def describe(self, strategy_id: str) -> dict[str, Any]:
        try:
            return self._classes[strategy_id].contract()
        except KeyError as exc:
            raise PythonStrategyContractError(f"Python strategy '{strategy_id}' is not registered") from exc

    def catalog(self) -> list[dict[str, Any]]:
        return [self._classes[key].contract() for key in sorted(self._classes)]

    def catalog_with_discovery(self) -> list[dict[str, Any]]:
        catalog = []
        for key in sorted(self._classes):
            contract = dict(self._classes[key].contract())
            contract["discovery"] = dict(self._provenance[key])
            for parameter in contract.get("parameter_schema", {}).values():
                if isinstance(parameter, dict):
                    parameter["ui_control"] = (
                        "checkbox" if parameter.get("type") in {"bool", "boolean"} else "input"
                    )
            catalog.append(contract)
        return catalog

    def record_load_error(self, *, source: str, target: str, error: BaseException) -> None:
        item = {"source": source, "target": target, "error_type": type(error).__name__}
        # Only PhotonTest's own contract text is kept; foreign messages may carry secrets.
        if isinstance(error, PythonStrategyContractError):
            item["message"] = str(error)[:200]
        self._load_errors.append(item)

    def load_errors(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._load_errors]

    def ids(self) -> Iterable[str]:
        return tuple(sorted(self._classes))


python_strategy_registry = PythonStrategyRegistry()


def register_python_strategy(strategy_class: type[PythonStrategy]) -> type[PythonStrategy]:
    """Register a trusted local strategy class for config/Desk execution."""
    return python_strategy_registry.register(strategy_class)


def create_python_strategy(strategy_id: str, parameters: dict[str, Any] | None = None) -> PythonStrategy:
    return python_strategy_registry.create(strategy_id, parameters)


def list_python_strategies(*, include_discovery: bool = False) -> list[dict[str, Any]]:
    return (
        python_strategy_registry.catalog_with_discovery()
        if include_discovery
        else python_strategy_registry.catalog()
    )


def python_strategy_load_errors() -> list[dict[str, str]]:
    return python_strategy_registry.load_errors()


def discover_python_strategies(
    *,
    project_modules: Iterable[str] = (),
    allowed_project_roots: Iterable[str | Path] = (),
    registry: PythonStrategyRegistry | None = None,
    entry_points: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Discover trusted unsandboxed strategies into the existing registry."""
    target_registry = registry or python_strategy_registry
    resolved_roots: list[Path] = []
    for root in allowed_project_roots:
        try:
            resolved_roots.append(Path(root).resolve(strict=True))
        except OSError as exc:
            target_registry.record_load_error(source="project_root", target=str(root), error=exc)
    roots = tuple(resolved_roots)
    if entry_points is None:
        discovered = importlib.metadata.entry_points()
        entry_points = discovered.select(group="photontest.strategies")
    loaded: list[str] = []
    for entry_point in entry_points:
        label = str(getattr(entry_point, "name", "<unnamed>"))
        try:
            strategy_class = entry_point.load()
            dist = getattr(entry_point, "dist", None)
            target_registry.register(
                strategy_class,
                provenance={
                    **_class_provenance(strategy_class),
                    "source": "entry_point",
                    "entry_point": label,
                    "distribution": str(getattr(dist, "name", "") or ""),
                    "distribution_version": str(getattr(dist, "version", "") or ""),
                },
            )
            loaded.append(strategy_class.strategy_id)
        except Exception as exc:  # isolate a broken plugin; never return its message
            target_registry.record_load_error(source="entry_point", target=label, error=exc)
    for module_name in project_modules:
        label = str(module_name)
        try:
            if not roots:
                raise PythonStrategyContractError("trusted project roots are required")
            spec = importlib.util.find_spec(label)
            if spec is None or spec.origin is None:
                raise ModuleNotFoundError(label)
            origin = Path(spec.origin).resolve(strict=True)
            if not any(origin == root or root in origin.parents for root in roots):
                raise PythonStrategyContractError("project module is outside configured roots")
            before = set(target_registry.ids())
            importlib.import_module(label)
            loaded.extend(sorted(set(target_registry.ids()) - before))
        except Exception as exc:  # redacted type/source/target only
            target_registry.record_load_error(source="project_module", target=label, error=exc)
    return {
        "loaded_strategy_ids": sorted(set(loaded)),
        "load_errors": target_registry.load_errors(),
        "restart_required_for_code_changes": True,
        "execution_boundary": "trusted_local_unsandboxed",
    }


def _class_provenance(strategy_class: type[PythonStrategy]) -> dict[str, Any]:
    module_name = strategy_class.__module__
    module = importlib.import_module(module_name)
    raw_path = getattr(module, "__file__", None)
    code_hash = ""
    if raw_path:
        source = Path(raw_path).resolve()
        if source.is_file():
            code_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    return {
        "source": "direct_registration",
        "module": module_name,
        "qualname": strategy_class.__qualname__,
        "code_sha256": code_hash,
    }


def _register_builtins() -> None:
    from .builtin_python_strategies import MovingAveragePythonStrategy

    python_strategy_registry.register(MovingAveragePythonStrategy)


_register_builtins()
