"""Pure identity records for resumable deterministic optimization plans."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from photontest.research.provenance import identity


OPTIMIZATION_IDENTITY_SCHEMA_VERSION = 1
PHOTON_ENGINE_CONTRACT_VERSION = "photon-engine-v3"
PHOTON_RESEARCH_CONTRACT_VERSION = "research-optimizer-v1"
_IMMUTABLE_BUILD_ID_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$")
_DISTRIBUTION_PACKAGE_ROOTS = frozenset(
    {
        "photontest",
        "photontest_agent",
        "photontest_bootstrap",
        "photontest_mcp",
        "photondesk",
    }
)


def _installed_distribution_identity() -> str | None:
    """Hash the installed wheel payload; editable/source installs are not releases."""

    try:
        installed = distribution("photontest")
    except PackageNotFoundError:
        return None
    files = tuple(installed.files or ())
    for entry in files:
        relative = Path(str(entry))
        if relative.name == "direct_url.json":
            try:
                direct_url = json.loads(installed.locate_file(entry).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if direct_url.get("dir_info", {}).get("editable") is True:
                return None
        if relative.name.startswith("__editable__"):
            return None

    digest = hashlib.sha256()
    included = 0
    for entry in sorted(files, key=str):
        relative = Path(str(entry))
        parts = relative.parts
        in_package = bool(parts) and parts[0] in _DISTRIBUTION_PACKAGE_ROOTS
        in_metadata = ".dist-info" in relative.as_posix() and (
            relative.name in {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt"}
            or "licenses" in parts
        )
        if not (in_package or in_metadata) or relative.suffix == ".pyc" or "__pycache__" in parts:
            continue
        path = installed.locate_file(entry)
        try:
            content = path.read_bytes()
        except OSError:
            return None
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
        included += 1
    return f"sha256:{digest.hexdigest()}" if included else None


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


class OptimizationIdentityError(ValueError):
    pass


class OptimizationIdentityMismatch(OptimizationIdentityError):
    def __init__(self, fields: tuple[str, ...]) -> None:
        self.fields = fields
        super().__init__(f"Optimization identity mismatch: {', '.join(fields)}")


@dataclass(frozen=True, slots=True)
class OptimizationRunIdentity:
    engine_contract_version: str
    research_contract_version: str
    implementation_identity: str
    base_strategy_identity: str
    data_identity: str
    sample_descriptor: Mapping[str, Any]
    method: str
    ordered_parameter_space: tuple[tuple[str, tuple[Any, ...]], ...]
    seed: int
    n_iter: int
    max_trials: int
    objective_identity: str
    direction: str
    initial_capital: float
    engine_options: Mapping[str, Any]
    capture_returns: bool
    cost_model: Mapping[str, Any]
    schema_version: int = OPTIMIZATION_IDENTITY_SCHEMA_VERSION

    @property
    def document(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "engine_contract_version": self.engine_contract_version,
            "research_contract_version": self.research_contract_version,
            "implementation_identity": self.implementation_identity,
            "base_strategy_identity": self.base_strategy_identity,
            "data_identity": self.data_identity,
            "sample_descriptor": _thaw(self.sample_descriptor),
            "method": self.method,
            "ordered_parameter_space": _thaw(self.ordered_parameter_space),
            "seed": self.seed,
            "n_iter": self.n_iter,
            "max_trials": self.max_trials,
            "objective_identity": self.objective_identity,
            "direction": self.direction,
            "initial_capital": self.initial_capital,
            "engine_options": _thaw(self.engine_options),
            "capture_returns": self.capture_returns,
            "cost_model": _thaw(self.cost_model),
        }

    @property
    def digest(self) -> str:
        return identity(self.document)


def build_optimization_run_identity(
    *,
    implementation_identity: str | None,
    implementation_dirty: bool,
    base_strategy_identity: str,
    data_identity: str,
    sample_descriptor: Mapping[str, Any],
    method: str,
    parameter_space: Mapping[str, Any],
    seed: int,
    n_iter: int,
    max_trials: int,
    objective: Any,
    objective_identity: str | None,
    direction: str,
    initial_capital: float,
    engine_options: Mapping[str, Any] | None,
    capture_returns: bool,
    cost_model: Mapping[str, Any] | None = None,
) -> OptimizationRunIdentity:
    implementation = str(implementation_identity or "").strip()
    if not implementation or implementation_dirty:
        raise OptimizationIdentityError(
            "Resume requires a stable, clean implementation identity"
        )
    base_identity = str(base_strategy_identity or "").strip()
    if not base_identity:
        raise OptimizationIdentityError(
            "Resume requires a stable base strategy or builder identity"
        )
    normalized_data_identity = str(data_identity or "").strip()
    if not normalized_data_identity:
        raise OptimizationIdentityError("Resume requires a stable data identity")
    if not sample_descriptor:
        raise OptimizationIdentityError("Resume requires a non-empty sample descriptor")
    objective_name = str(objective_identity or "").strip()
    if callable(objective) and not objective_name:
        raise OptimizationIdentityError(
            "Callable objectives require an explicit stable objective_identity"
        )
    if not objective_name:
        objective_name = str(objective).strip()
    if not objective_name:
        raise OptimizationIdentityError("objective_identity must be non-empty")
    normalized_method = str(method).strip().lower()
    if normalized_method not in {"grid", "random"}:
        raise OptimizationIdentityError(
            "Resume identity supports only deterministic grid or seeded random methods"
        )
    normalized_direction = str(direction).strip().lower()
    if normalized_direction not in {"min", "max"}:
        raise OptimizationIdentityError("direction must be 'min' or 'max'")
    ordered_space = tuple(
        (str(key), tuple(value) if isinstance(value, (list, tuple)) else (value,))
        for key, value in parameter_space.items()
    )
    return OptimizationRunIdentity(
        engine_contract_version=PHOTON_ENGINE_CONTRACT_VERSION,
        research_contract_version=PHOTON_RESEARCH_CONTRACT_VERSION,
        implementation_identity=implementation,
        base_strategy_identity=base_identity,
        data_identity=normalized_data_identity,
        sample_descriptor=_freeze(sample_descriptor),
        method=normalized_method,
        ordered_parameter_space=_freeze(ordered_space),
        seed=int(seed),
        n_iter=int(n_iter),
        max_trials=int(max_trials),
        objective_identity=objective_name,
        direction=normalized_direction,
        initial_capital=float(initial_capital),
        engine_options=_freeze(engine_options or {}),
        capture_returns=bool(capture_returns),
        cost_model=_freeze(cost_model or {}),
    )


def require_matching_identity(
    expected: OptimizationRunIdentity, actual: OptimizationRunIdentity
) -> None:
    expected_document = expected.document
    actual_document = actual.document
    fields = tuple(
        key
        for key in expected_document
        if expected_document.get(key) != actual_document.get(key)
    )
    if fields:
        raise OptimizationIdentityMismatch(fields)


def resolve_implementation_identity(
    *, explicit_identity: str | None = None, source_root: str | Path | None = None
) -> tuple[str | None, bool]:
    """Resolve an immutable release or Git commit/tree identity and tracked-source dirtiness."""

    explicit = str(
        explicit_identity
        or os.environ.get("PHOTONTEST_IMPLEMENTATION_IDENTITY")
        or ""
    ).strip()
    root = Path(source_root or Path(__file__).resolve().parents[2]).resolve()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        tree = subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "photontest",
                "photontest_bootstrap",
                "photondesk/backend/photondesk",
                "pyproject.toml",
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        installed_identity = _installed_distribution_identity()
        if installed_identity is None:
            return None, True
        if explicit and (
            not _IMMUTABLE_BUILD_ID_RE.fullmatch(explicit)
            or explicit.lower() != installed_identity
        ):
            return None, True
        return installed_identity, False
    if not commit or not tree:
        return None, True
    return f"git:{commit}:tree:{tree}", bool(status.strip())


__all__ = [
    "OPTIMIZATION_IDENTITY_SCHEMA_VERSION",
    "PHOTON_ENGINE_CONTRACT_VERSION",
    "PHOTON_RESEARCH_CONTRACT_VERSION",
    "OptimizationIdentityError",
    "OptimizationIdentityMismatch",
    "OptimizationRunIdentity",
    "build_optimization_run_identity",
    "require_matching_identity",
    "resolve_implementation_identity",
]
