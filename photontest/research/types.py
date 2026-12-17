# SPDX-License-Identifier: MIT
"""Shared research dataclasses: param-target routing + IS/OOS metric grouping.

- ``ParamTarget`` / ``parse_param_target`` route an optimizer param key to either an
  engine option or a (possibly wildcard) strategy variable. A bare key stays an engine
  option for back-compat with the pre-P0 engine-options-only param space.
- ``IsOosMetrics`` groups in-sample and out-of-sample metric dicts by metric name so
  reporting can render them side by side (HARD §5.1 convention).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol, Union, runtime_checkable

# A search space maps a param key to either a (lo, hi) numeric bound tuple or a discrete choice list.
ParamSpace = dict[str, Union[tuple, list]]


SAMPLE_DESCRIPTOR_SCHEMA_VERSION = "photontest.research-sample.v1"
SAMPLE_ROLES = frozenset({
    "in_sample", "training", "validation", "out_of_sample", "warmup",
    "monte_carlo",
})


@dataclass(frozen=True)
class SampleDescriptor:
    """Small, serializable identity for evidence-producing samples."""

    role: str
    start: Optional[str]
    end: Optional[str]
    warmup_bars: int = 0
    warmup_start: Optional[str] = None
    lineage: str = ""
    data_identity: Optional[str] = None
    run_identity: Optional[str] = None
    sample_index: Optional[int] = None
    index_identity: Optional[str] = None
    transformation: Optional[str] = None
    schema_version: str = SAMPLE_DESCRIPTOR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.role not in SAMPLE_ROLES:
            raise ValueError(f"unknown sample role {self.role!r}")
        if int(self.warmup_bars) < 0:
            raise ValueError("warmup_bars must be >= 0")
        if not str(self.lineage).strip():
            raise ValueError("sample lineage is required")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Searcher(Protocol):
    """Adaptive-search driver: propose a config (``ask``), score it back (``tell``).

    ``ask()`` returns the next config to evaluate, or ``None`` when the eval budget is exhausted.
    ``tell(config, objective)`` feeds the realized objective back so the next proposal can adapt.
    Implementations own a LOCAL seeded RNG (never the global one) so a given (space, n_iter, seed)
    reproduces the same proposal sequence, and they honor ``direction`` ("max" | "min")."""

    def ask(self) -> Optional[dict]: ...

    def tell(self, config: dict, objective: Any) -> None: ...


@dataclass(frozen=True)
class ParamTarget:
    """Routing target for an optimizer parameter key.

    kind:     "engine_option" | "strategy_var"
    strategy: strategy id for strategy_var (may be "*" wildcard); "*" for engine_option
    name:     option/variable name
    """

    kind: str
    strategy: str
    name: str


def parse_param_target(key: str) -> ParamTarget:
    """Parse a param key into a ``ParamTarget``.

    - ``"engine.<opt>"``         -> engine_option / "*" / opt
    - ``"strategy.<id>.<var>"``  -> strategy_var / id (may be "*") / var
    - bare ``"<key>"``           -> engine_option / "*" / key  (back-compat)
    - any other prefix           -> ValueError
    """
    parts = key.split(".")
    if len(parts) == 1:
        # bare key: back-compat with today's engine-options-only space
        return ParamTarget(kind="engine_option", strategy="*", name=key)
    prefix = parts[0]
    if prefix == "engine":
        return ParamTarget(kind="engine_option", strategy="*", name=".".join(parts[1:]))
    if prefix == "strategy":
        return ParamTarget(kind="strategy_var", strategy=parts[1], name=".".join(parts[2:]))
    raise ValueError(
        f"unknown param-target prefix in {key!r}; use engine.<opt> or strategy.<id>.<var>"
    )


@dataclass(frozen=True)
class IsOosMetrics:
    """In-sample / out-of-sample metric dicts, grouped by metric for side-by-side reporting."""

    is_: dict
    oos: dict

    @classmethod
    def from_results(cls, is_result: dict, oos_result: dict) -> "IsOosMetrics":
        return cls(is_=dict(is_result), oos=dict(oos_result))

    def grouped(self) -> dict:
        """Return ``{metric: {"is": v_is, "oos": v_oos}}`` over the union of keys (missing -> None)."""
        keys = list(self.is_.keys()) + [k for k in self.oos if k not in self.is_]
        return {k: {"is": self.is_.get(k), "oos": self.oos.get(k)} for k in keys}
