"""Authoritative, fail-closed portfolio resolution for managed runs."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Literal, Mapping

from ..domain.models import RunSpec
from ..domain.portfolio_config import PortfolioConfig, get_all_builtin_portfolios
from photontest.account_models import AccountModelError, validate_account_model
from photontest.data_identity import normalize_identity_value


class RunResolutionError(ValueError):
    """The requested portfolio cannot be resolved without changing its meaning."""


PortfolioSource = Literal[
    "explicit",
    "inline_snapshot",
    "artifact_snapshot",
    "store",
    "explicit_demo",
]


@dataclass(frozen=True)
class ResolvedPortfolio:
    config: PortfolioConfig
    canonical_json: str
    config_hash: str
    source: PortfolioSource
    warnings: tuple[str, ...] = ()


RUN_IDENTITY_SCHEMA_VERSION = "photontest.run-identity.v1"


@dataclass(frozen=True)
class ResolvedRun:
    portfolio: ResolvedPortfolio
    canonical_json: str
    run_hash: str
    data_bound: bool
    warnings: tuple[str, ...] = ()


_ROUTING_OPTION_KEYS = frozenset(
    {
        "demo_portfolio",
        "use_portfolio_config",
        "portfolio_config_json",
        "portfolio_config_path",
        "_portfolio_config_deferred",
    }
)
_NON_SEMANTIC_OPTION_KEYS = frozenset(
    {
        "max_workers",
        "parallel_indicators",
        "setup_memory_fraction",
        "phase_timing_path",
        "phase_timing_bar_interval",
        "simulation_subphase_timing",
        # the compiled bar core returns the loop's result bit for bit; it changes speed only
        "bar_core",
        "allocator_trace_path",
        "include_allocator_debug",
        "include_pnl_attribution",
        "include_refused_entries",
        "trace_strategies",
    }
)
_RUNTIME_PROVENANCE_KEYS = frozenset(
    {"resolved_portfolio", "execution_preview", "loaded_data", "input_manifest"}
)


def _canonical_payload(config: PortfolioConfig) -> dict:
    payload = config.to_dict()
    # Editorial timestamps do not affect execution and otherwise make equivalent
    # built-in/demo configurations acquire different identities at import time.
    payload.pop("created_at", None)
    payload.pop("updated_at", None)
    # Setup and diagnostic controls never change results, including when the optimizer
    # copies them into a candidate's portfolio snapshot rather than just the RunSpec.
    if isinstance(payload.get("engine_options"), dict):
        payload["engine_options"] = {
            key: value for key, value in payload["engine_options"].items()
            if key not in _NON_SEMANTIC_OPTION_KEYS
        }
    return payload


def _canonicalize(config: PortfolioConfig) -> tuple[str, str]:
    canonical = json.dumps(
        _canonical_payload(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return canonical, sha256(canonical.encode("utf-8")).hexdigest()


def _portable_data_source(value: str) -> Any:
    text = str(value or "").strip()
    if ":" in text and not Path(text).is_absolute():
        return text
    if "/" in text or "\\" in text:
        return {"kind": "file", "name": Path(text).name}
    return text


def _canonical_engine_options(options: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    from .engine_options_schema import sanitize_engine_options

    semantic_input = {
        key: value
        for key, value in dict(options or {}).items()
        if key not in _ROUTING_OPTION_KEYS and key not in _NON_SEMANTIC_OPTION_KEYS
    }
    clean, warnings, errors = sanitize_engine_options(
        semantic_input,
        fill_defaults=True,
        allow_legacy_engine=True,
        strip_reserved=False,
    )
    if errors:
        raise RunResolutionError("Invalid engine options: " + "; ".join(errors))
    # Filling defaults puts the setup settings back. They never change results; keep the
    # values the identity has always carried (parallel_indicators was False by default
    # before setup ran on many cores), so run identities and optimization journals stay valid.
    clean["parallel_indicators"] = False
    # The removed option was previously defaulted to "threads" in canonical JSON. Retain
    # that identity field when omitted, while supplied values fail schema validation above.
    clean["parallel_backend"] = "threads"
    # The Desk schema used to fill these in, and the engine never read them; keep the values the
    # identity has always carried (a stored array mode never changed results either).
    clean.setdefault("dtype", "float32")
    clean.update(use_arrays_single=False, use_arrays_multi=False, max_same_symbol_side_aware=False)
    clean.pop("setup_memory_fraction", None)
    # gap_aware_exits (removed 2026-11-18; no engine read it) keeps its identity value: the Desk
    # schema filled False, and a dropped True stays True.
    clean["gap_aware_exits"] = semantic_input.get("gap_aware_exits") is True
    return clean, tuple(str(warning) for warning in warnings)


def _canonical_data_manifest(manifest: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if manifest is None:
        return None
    payload = dict(manifest)
    for key in ("manifest_id", "manifest_sha256", "source_files"):
        payload.pop(key, None)
    return normalize_identity_value(payload)


def resolve_run_identity(
    spec: RunSpec,
    *,
    explicit: PortfolioConfig | None = None,
    artifact_root: Path | None = None,
    data_manifest: Mapping[str, Any] | None = None,
) -> ResolvedRun:
    """Resolve one semantic run identity, optionally bound to loaded data.

    Presentation fields, worker settings, snapshot carrier paths, and mapping
    insertion order do not affect identity. Strategy economics, selectors,
    costs, normalized engine options, and the loaded-data manifest do.
    """
    portfolio = resolve_run_portfolio(
        spec, explicit=explicit, artifact_root=artifact_root
    )
    options, option_warnings = _canonical_engine_options(spec.engine_options or {})
    provenance = {
        key: value
        for key, value in dict(spec.data_provenance or {}).items()
        if key not in _RUNTIME_PROVENANCE_KEYS
    }
    payload = {
        "schema_version": RUN_IDENTITY_SCHEMA_VERSION,
        "portfolio": json.loads(portfolio.canonical_json),
        "run": {
            "data_source": _portable_data_source(spec.data_source),
            "start_date": str(spec.start_date),
            "end_date": str(spec.end_date),
            "initial_capital": float(spec.initial_capital),
            "engine_options": options,
            "data_provenance": normalize_identity_value(provenance),
        },
        "data_manifest": _canonical_data_manifest(data_manifest),
    }
    canonical = json.dumps(
        normalize_identity_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return ResolvedRun(
        portfolio=portfolio,
        canonical_json=canonical,
        run_hash=sha256(canonical.encode("utf-8")).hexdigest(),
        data_bound=data_manifest is not None,
        warnings=tuple((*portfolio.warnings, *option_warnings)),
    )


def _parse_config(raw: object, *, origin: str) -> PortfolioConfig:
    try:
        if isinstance(raw, str):
            decoded = json.loads(raw)
        elif isinstance(raw, dict):
            decoded = raw
        else:
            raise TypeError(f"expected JSON object, got {type(raw).__name__}")
        if not isinstance(decoded, dict):
            raise TypeError(f"expected JSON object, got {type(decoded).__name__}")
        return PortfolioConfig.from_dict(decoded)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RunResolutionError(f"Invalid {origin} portfolio snapshot: {exc}") from exc


def _validate(config: PortfolioConfig) -> None:
    if not isinstance(config.name, str) or not config.name.strip():
        raise RunResolutionError("Portfolio name must be non-empty")
    if not config.strategies:
        raise RunResolutionError("Portfolio must contain at least one strategy")
    names = [str(strategy.name).strip() for strategy in config.strategies]
    if any(not name for name in names):
        raise RunResolutionError("Every strategy must have a non-empty name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise RunResolutionError(
            "Strategy names must be unique: " + ", ".join(duplicates)
        )

    from photontest.python_strategy_registry import python_strategy_registry

    registered = set(python_strategy_registry.ids())
    for strategy in config.strategies:
        if str(strategy.strategy_type).strip().lower() != "python":
            continue
        strategy_id = str(strategy.python_strategy_id or strategy.python_class or "").strip()
        if not strategy_id:
            raise RunResolutionError(
                f"Python strategy '{strategy.name}' has no python_strategy_id"
            )
        if strategy_id not in registered:
            raise RunResolutionError(f"Python strategy '{strategy_id}' is not registered")
    asset_class = "equity"
    if config.live_hints is not None:
        hinted = str(config.live_hints.asset_class or "equity").strip().lower()
        asset_class = {
            "crypto": "crypto_spot",
            "future": "futures",
        }.get(hinted, hinted)
    configured_asset = str((config.engine_options or {}).get("asset_class") or "").strip().lower()
    if configured_asset:
        asset_class = configured_asset
    raw_metadata = (config.engine_options or {}).get("instrument_metadata_by_symbol")
    if raw_metadata is not None and not isinstance(raw_metadata, Mapping):
        raise RunResolutionError(
            "Portfolio engine_options.instrument_metadata_by_symbol must be an object"
        )
    try:
        validate_account_model(
            config.account_model,
            asset_class=asset_class,
            instrument_metadata=raw_metadata if isinstance(raw_metadata, Mapping) else None,
            required_symbols=(
                tuple(str(symbol) for symbol in raw_metadata)
                if isinstance(raw_metadata, Mapping)
                else None
            ),
            declared_sides=tuple(
                str(strategy.side)
                for strategy in config.strategies
                if not bool(getattr(strategy, "is_tracker", False))
            ),
            requested_leverage=(
                (config.engine_options or {}).get("max_leverage", 1.0)
                if bool((config.engine_options or {}).get("enable_leverage", False))
                else 1.0
            ),
        )
    except AccountModelError as exc:
        raise RunResolutionError(str(exc)) from exc


def _artifact_file(artifact_root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise RunResolutionError("portfolio_config_path must be a non-empty relative path")
    root = artifact_root.resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise RunResolutionError("portfolio_config_path escapes the artifact root") from exc
    if not candidate.is_file():
        raise RunResolutionError(f"Portfolio artifact snapshot does not exist: {relative}")
    return candidate


def resolve_run_portfolio(
    spec: RunSpec,
    *,
    explicit: PortfolioConfig | None = None,
    artifact_root: Path | None = None,
) -> ResolvedPortfolio:
    """Resolve exactly one validated portfolio and bind its execution identity.

    Precedence is explicit object, inline frozen snapshot, artifact frozen snapshot,
    persistent store, then an explicitly opted-in built-in demo. A configured source
    that is malformed or missing blocks; resolution never skips to a lower-priority
    source after such an error.
    """

    options = dict(spec.engine_options or {})
    source: PortfolioSource
    warnings: list[str] = []

    if explicit is not None:
        if not isinstance(explicit, PortfolioConfig):
            raise RunResolutionError("explicit portfolio must be a PortfolioConfig")
        config = explicit
        source = "explicit"
    elif "portfolio_config_json" in options:
        config = _parse_config(
            options.get("portfolio_config_json"), origin="inline"
        )
        source = "inline_snapshot"
    elif "portfolio_config_path" in options:
        if artifact_root is None:
            raise RunResolutionError(
                "portfolio_config_path requires an artifact_root"
            )
        path = _artifact_file(Path(artifact_root), options.get("portfolio_config_path"))
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise RunResolutionError(f"Cannot read portfolio artifact snapshot: {exc}") from exc
        config = _parse_config(raw, origin="artifact")
        source = "artifact_snapshot"
    elif bool(options.get("use_portfolio_config", False)):
        from .portfolio_store import get_portfolio_store

        try:
            config = get_portfolio_store().get(spec.portfolio_name)
        except Exception as exc:
            raise RunResolutionError(
                f"Cannot load PortfolioConfig '{spec.portfolio_name}': {exc}"
            ) from exc
        if config is None:
            raise RunResolutionError(
                f"No PortfolioConfig found for '{spec.portfolio_name}'"
            )
        source = "store"
    elif bool(options.get("demo_portfolio", False)):
        demos = get_all_builtin_portfolios()
        demo_name = spec.portfolio_name if spec.portfolio_name in demos else "MomentumDemo"
        config = demos[demo_name]
        source = "explicit_demo"
        if demo_name != spec.portfolio_name:
            warnings.append(
                f"Explicit demo request resolved unknown '{spec.portfolio_name}' to '{demo_name}'"
            )
    else:
        raise RunResolutionError(
            "No portfolio source was requested. Supply a PortfolioConfig, a frozen "
            "snapshot, use_portfolio_config=true, or demo_portfolio=true."
        )

    _validate(config)
    canonical, config_hash = _canonicalize(config)
    return ResolvedPortfolio(
        config=config,
        canonical_json=canonical,
        config_hash=config_hash,
        source=source,
        warnings=tuple(warnings),
    )
