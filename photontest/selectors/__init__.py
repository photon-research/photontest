"""Public selector package surface.

This package exports the selector contract, artifact model, alias binder, and
snapshot builder as one shared substrate for backtest and live compile paths.
"""

from .contracts import (
    SELECTOR_CONTRACT_VERSION,
    SELECTOR_INTERNAL_PORTFOLIO_KEY,
    SELECTOR_INTERNAL_PREFIX,
    SELECTOR_INTERNAL_STRATEGY_KEY,
    SELECTOR_PUBLIC_KEYS,
    SUPPORTED_SELECTOR_PARTIAL_INPUT_POLICIES,
    NormalizedSelectorSpec,
    SelectorContractError,
    build_shared_selector_scope_id,
    build_strategy_selector_scope_id,
    normalize_selector_spec,
    selector_public_dict,
)
from .artifacts import SelectorArtifactRow, SelectorCarryArtifactRow, SelectorSnapshotResult
from .aliases import (
    SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY,
    SELECTOR_CARRY_OUTPUT_KEYS,
    SELECTOR_FROZEN_ALIAS_TO_OUTPUT_KEY,
    SELECTOR_PUBLIC_ALIAS_NAMES,
    SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY,
    SelectorAliasError,
    bind_selector_aliases,
    build_selector_internal_matrix_name,
    rewrite_selector_aliases,
    selector_provenance_summary,
    strategy_selector_dependency_metadata,
    strategy_uses_selector_aliases,
    validate_selector_library_usage,
)
from .build import (
    SELECTOR_SNAPSHOT_FEATURE_NAMES,
    SelectorBuildError,
    build_selector_snapshot,
    build_selector_snapshots,
)

__all__ = [
    "SELECTOR_CONTRACT_VERSION",
    "SELECTOR_INTERNAL_PORTFOLIO_KEY",
    "SELECTOR_INTERNAL_PREFIX",
    "SELECTOR_INTERNAL_STRATEGY_KEY",
    "SELECTOR_PUBLIC_KEYS",
    "SUPPORTED_SELECTOR_PARTIAL_INPUT_POLICIES",
    "NormalizedSelectorSpec",
    "SelectorContractError",
    "SelectorArtifactRow",
    "SelectorCarryArtifactRow",
    "SelectorAliasError",
    "SelectorBuildError",
    "SelectorSnapshotResult",
    "SELECTOR_CARRY_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_CARRY_OUTPUT_KEYS",
    "SELECTOR_FROZEN_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_PUBLIC_ALIAS_NAMES",
    "SELECTOR_PUBLIC_ALIAS_TO_OUTPUT_KEY",
    "SELECTOR_SNAPSHOT_FEATURE_NAMES",
    "bind_selector_aliases",
    "build_selector_internal_matrix_name",
    "build_shared_selector_scope_id",
    "build_selector_snapshot",
    "build_selector_snapshots",
    "build_strategy_selector_scope_id",
    "normalize_selector_spec",
    "rewrite_selector_aliases",
    "selector_provenance_summary",
    "selector_public_dict",
    "strategy_selector_dependency_metadata",
    "strategy_uses_selector_aliases",
    "validate_selector_library_usage",
]