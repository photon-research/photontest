"""Shared run spec building logic for GUI, batch, and agent workflows.

This module provides a single source of truth for:
- Merging portfolio defaults with per-run overrides
- Sanitizing engine options
- Setting required/reserved keys (use_portfolio_config, portfolio_config_json, engine)
- Building a complete RunSpec from a PortfolioConfig

All run-creating code paths (manual runs, batch, sweeps, agent) should use these
helpers to ensure consistent behavior and reproducibility.
"""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path
from typing import Optional, Any
import itertools
from photontest.ast_analysis import collect_variables
from photontest.data_identity import canonical_json_bytes
from photontest.expr_parser import parse_expression
from photontest.data_sources.pit_contract import sha256_file
from ..domain.models import RunSpec
from ..domain.portfolio_config import PortfolioConfig
from .engine_options_schema import (
    sanitize_engine_options, merge_engine_options, DEFAULT_ENGINE, RESERVED_KEYS
)

# Size threshold for inline portfolio config (200KB). Larger snapshots use artifact file.
MAX_PORTFOLIO_CONFIG_INLINE_BYTES = 200_000


def _expression_depends_on_membership(
    expression: str | None,
    membership_alias: str,
    library: dict[str, str],
    seen: set[str] | None = None,
) -> bool:
    if not expression:
        return False
    try:
        variables = {name.lower() for name in collect_variables(parse_expression(str(expression)))}
    except Exception:
        return False
    target = membership_alias.lower()
    if target in variables:
        return True
    library_by_lower = {str(key).lower(): str(value) for key, value in library.items()}
    visited = set(seen or ())
    for name in variables:
        if name in visited or name not in library_by_lower:
            continue
        visited.add(name)
        if _expression_depends_on_membership(
            library_by_lower[name], membership_alias, library, visited
        ):
            return True
    return False


def _dsl_strategy_has_membership_gate(
    portfolio_config: PortfolioConfig,
    strategy: Any,
    membership_alias: str,
) -> bool:
    if _expression_depends_on_membership(
        getattr(strategy, "entry_setup", None),
        membership_alias,
        portfolio_config.library,
    ):
        return True
    selector = getattr(strategy, "selector", None)
    selector_ref = getattr(strategy, "selector_ref", None)
    if not isinstance(selector, dict) and selector_ref:
        selector = portfolio_config.selectors.get(str(selector_ref))
    if not isinstance(selector, dict):
        return False
    return _expression_depends_on_membership(
        str(selector.get("universe") or ""),
        membership_alias,
        portfolio_config.library,
    )


def resolve_run_data_provenance(
    portfolio_config: PortfolioConfig,
    data_source: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    raw = getattr(portfolio_config, "data_provenance", None)
    if not isinstance(raw, dict):
        return None, []
    identity = copy.deepcopy(raw)
    warnings: list[str] = []
    if identity.get("quality_label") != "validated_pit_membership":
        return identity, warnings

    supplied_identity_hash = str(identity.get("identity_sha256") or "").lower()
    bound_payload = dict(identity)
    bound_payload.pop("identity_sha256", None)
    expected_identity_hash = hashlib.sha256(canonical_json_bytes(bound_payload)).hexdigest()
    if supplied_identity_hash != expected_identity_hash:
        identity["quality_label"] = "provenance_only"
        identity["pit_claim_status"] = "invalid_identity_binding"
        warnings.append(
            "Validated PIT label downgraded: compact data identity binding is invalid. "
            "Re-run the PIT validator and attach its newly generated identity without editing it."
        )
        return identity, warnings

    expected_hash = str(identity.get("dataset_sha256") or "").lower()
    path = Path(str(data_source))
    if not expected_hash or not path.is_file() or sha256_file(path) != expected_hash:
        identity["quality_label"] = "provenance_only"
        identity["pit_claim_status"] = "stale_dataset_identity"
        warnings.append(
            "Validated PIT label downgraded: the current dataset file does not match the validated SHA-256. "
            "Restore the validated file or validate the replacement dataset and use its new provenance."
        )
        return identity, warnings

    membership_alias = str(identity.get("membership_column") or "is_in_universe")
    reviews: list[dict[str, str]] = []
    all_dsl_gated = True
    has_python = False
    for strategy in portfolio_config.strategies:
        name = str(getattr(strategy, "name", "unnamed"))
        if str(getattr(strategy, "strategy_type", "dsl")).lower() == "python":
            has_python = True
            reviews.append({"strategy": name, "status": "manual_membership_review"})
            continue
        gated = _dsl_strategy_has_membership_gate(portfolio_config, strategy, membership_alias)
        all_dsl_gated = all_dsl_gated and gated
        reviews.append(
            {"strategy": name, "status": "explicit_entry_gate" if gated else "missing_entry_gate"}
        )
    identity["membership_review"] = reviews
    if has_python or not all_dsl_gated:
        identity["quality_label"] = "provenance_only"
        identity["pit_claim_status"] = (
            "manual_membership_review" if has_python and all_dsl_gated else "entry_gate_unverified"
        )
        warnings.append(
            "Validated PIT label downgraded: every DSL entry path must reference the membership column; "
            "Python strategies require manual membership review. Add the declared membership gate to "
            "every DSL entry path; for Python, record a manual membership review before relying on PIT status."
        )
    else:
        identity["pit_claim_status"] = "validated_pit_membership"
    return identity, warnings


def check_portfolio_data_provenance(
    portfolio_config: PortfolioConfig,
    data_source: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Revalidate PIT provenance at a product entry point and update its snapshot."""

    checked, warnings = resolve_run_data_provenance(
        portfolio_config,
        str(data_source or portfolio_config.data_source),
    )
    portfolio_config.data_provenance = copy.deepcopy(checked)
    return portfolio_config.data_provenance, warnings


def _parse_flexdata_symbols_from_source(data_source: str) -> list[str]:
    ds = str(data_source or "").strip()
    if not ds.startswith("flexdata:"):
        return []
    raw = ds.split(":", 1)[1].strip()
    if not raw:
        return []
    return [s.strip() for s in raw.split(",") if s.strip()]


def _normalize_symbol_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [s.strip() for s in raw.split(",") if s.strip()]
    try:
        return [str(s).strip() for s in list(raw) if str(s).strip()]
    except Exception:
        return []


def _validate_data_source_option_consistency(data_source: str, engine_options: dict) -> tuple[list[str], list[str]]:
    """Validate cross-field consistency between data_source and engine options."""
    warnings: list[str] = []
    errors: list[str] = []
    ds = str(data_source or "").strip()
    opts = engine_options or {}
    has_universe = (
        opts.get("flexdata_universe") is not None
        or opts.get("flexdata_universe_kwargs") is not None
    )
    ds_symbols = _parse_flexdata_symbols_from_source(ds)
    opt_symbols = _normalize_symbol_list(opts.get("symbols_include"))
    if ds.startswith("flexdata"):
        if has_universe and (ds_symbols or opt_symbols):
            errors.append(
                "Flexdata conflict: use either symbols (data_source='flexdata:AAA,BBB' or engine_options.symbols_include) "
                "OR universe routing (engine_options.flexdata_universe / flexdata_universe_kwargs), not both."
            )
        if (not has_universe) and (not ds_symbols) and (not opt_symbols):
            errors.append(
                "Flexdata requires symbols or universe: provide data_source='flexdata:AAA,BBB', "
                "engine_options.symbols_include, or engine_options.flexdata_universe/flexdata_universe_kwargs."
            )
    else:
        if has_universe:
            errors.append(
                "engine_options.flexdata_universe/flexdata_universe_kwargs requires data_source='flexdata'."
            )
    return warnings, errors


def build_effective_engine_options(
    portfolio_config: PortfolioConfig,
    run_overrides: Optional[dict] = None,
    extra_options: Optional[dict] = None,
) -> tuple[dict, list[str], list[str]]:
    """Build effective engine options from portfolio defaults + overrides.
    
    Args:
        portfolio_config: The portfolio configuration (source of defaults)
        run_overrides: Optional per-run overrides (wins over portfolio defaults)
        extra_options: Optional additional options (e.g., benchmark_source)
    
    Returns:
        (effective_opts, warnings, errors)
        - effective_opts: Fully expanded, sanitized engine options with reserved keys set
        - warnings: Non-fatal issues (deprecated aliases, etc.)
        - errors: Fatal issues (invalid types, unknown keys, etc.)
        
    Notes:
        For large portfolio configs (> MAX_PORTFOLIO_CONFIG_INLINE_BYTES), the snapshot
        is deferred to file storage. In this case:
        - portfolio_config_path is set to "portfolio_config.json" (relative to artifact dir)
        - _portfolio_config_deferred is set to the JSON string (internal marker for ResultStore)
        - portfolio_config_json is omitted
        
        ResultStore.create_run() handles writing the deferred snapshot to the artifact file.
    """
    # Start with portfolio defaults
    portfolio_opts = dict(portfolio_config.engine_options or {})
    if portfolio_config.data_definitions is not None:
        portfolio_opts["data_definitions"] = copy.deepcopy(
            portfolio_config.data_definitions
        )
    if getattr(portfolio_config, "include_lists", None) is not None:
        portfolio_opts["include_lists"] = copy.deepcopy(
            portfolio_config.include_lists
        )
    
    # Merge per-run overrides on top
    if run_overrides:
        merged_opts = merge_engine_options(portfolio_opts, run_overrides)
    else:
        merged_opts = dict(portfolio_opts)
    
    # Merge extra options (e.g., benchmark_source from agent)
    if extra_options:
        merged_opts = merge_engine_options(merged_opts, extra_options)
    
    # Historical saved portfolios may still carry an explicit compatibility
    # engine. Preserve that here so reruns and clones stay faithful, while the
    # normal public validation path remains strict.
    effective_opts, warnings, errors = sanitize_engine_options(
        merged_opts,
        fill_defaults=True,
        allow_legacy_engine=True,
    )
    # Which keys the sanitizer filled from schema defaults. Only computable here -- once merged,
    # a filled default is indistinguishable from a value the caller stated, and the run manifest
    # would report an injected timeframe as explicit user configuration. Carried as an internal
    # marker (same convention as _portfolio_config_deferred below) and popped by the caller
    # before it can reach the engine or the persisted options.
    effective_opts["_injected_default_keys"] = tuple(
        sorted(set(effective_opts) - set(merged_opts))
    )
    
    if errors:
        return effective_opts, warnings, errors
    
    # Add required/reserved keys for reproducibility
    effective_opts["use_portfolio_config"] = True
    
    # Check snapshot size - defer large snapshots to artifact file
    config_json = portfolio_config.to_json()
    if len(config_json.encode('utf-8')) > MAX_PORTFOLIO_CONFIG_INLINE_BYTES:
        # Large snapshot: use file-based storage
        effective_opts["portfolio_config_path"] = "portfolio_config.json"
        effective_opts["_portfolio_config_deferred"] = config_json  # Internal marker
    else:
        # Small snapshot: inline in engine_options
        effective_opts["portfolio_config_json"] = config_json
    
    # Ensure engine is set (default to photon for new runs)
    if "engine" not in effective_opts:
        effective_opts["engine"] = DEFAULT_ENGINE
    
    return effective_opts, warnings, errors


def build_run_spec_from_portfolio(
    portfolio_config: PortfolioConfig,
    run_overrides: Optional[dict] = None,
    extra_options: Optional[dict] = None,
    tags: Optional[list[str]] = None,
    notes: str = "",
    start_date_override: Optional[str] = None,
    end_date_override: Optional[str] = None,
    initial_capital_override: Optional[float] = None,
    data_source_override: Optional[str] = None,
) -> tuple[RunSpec, list[str], list[str]]:
    """Build a complete RunSpec from a PortfolioConfig.
    
    Args:
        portfolio_config: The portfolio configuration
        run_overrides: Optional per-run engine option overrides
        extra_options: Optional additional engine options (e.g., benchmark_source)
        tags: Optional tags for the run
        notes: Optional notes for the run
        start_date_override: Override portfolio's start date
        end_date_override: Override portfolio's end date
        initial_capital_override: Override portfolio's initial capital
        data_source_override: Override portfolio's data source
    
    Returns:
        (run_spec, warnings, errors)
        - run_spec: Complete RunSpec ready for execution (None if errors)
        - warnings: Non-fatal issues
        - errors: Fatal issues (run_spec will be incomplete if errors)
    """
    effective_opts, warnings, errors = build_effective_engine_options(
        portfolio_config, run_overrides, extra_options
    )
    data_source = data_source_override or portfolio_config.data_source
    consistency_warnings, consistency_errors = _validate_data_source_option_consistency(data_source, effective_opts)
    if consistency_warnings:
        warnings.extend(consistency_warnings)
    if consistency_errors:
        errors.extend(consistency_errors)
    data_provenance, provenance_warnings = resolve_run_data_provenance(
        portfolio_config, data_source
    )
    warnings.extend(provenance_warnings)

    # Pop before constructing the spec: this marker must never reach the engine or be
    # persisted in engine_options.
    injected_option_keys = tuple(effective_opts.pop("_injected_default_keys", ()) or ())
    
    if errors:
        # Return a minimal spec (caller should check errors before using)
        return RunSpec(
            portfolio_name=portfolio_config.name,
            data_source=data_source,
            start_date=start_date_override or portfolio_config.start_date,
            end_date=end_date_override or portfolio_config.end_date,
            initial_capital=initial_capital_override or portfolio_config.initial_capital,
            engine_options=effective_opts,
            data_provenance=data_provenance,
            tags=tags or [],
            notes=notes,
            injected_option_keys=injected_option_keys,
        ), warnings, errors
    
    spec = RunSpec(
        portfolio_name=portfolio_config.name,
        data_source=data_source,
        start_date=start_date_override or portfolio_config.start_date,
        end_date=end_date_override or portfolio_config.end_date,
        initial_capital=initial_capital_override or portfolio_config.initial_capital,
        engine_options=effective_opts,
        data_provenance=data_provenance,
        tags=tags or [],
        notes=notes,
        injected_option_keys=injected_option_keys,
    )
    
    return spec, warnings, errors


def build_sweep_run_specs(
    portfolio_config: PortfolioConfig,
    param_ranges: dict[str, list[Any]],
    base_tags: Optional[list[str]] = None,
) -> tuple[list[RunSpec], list[str], list[str]]:
    """Build RunSpecs for a parameter sweep from a PortfolioConfig.
    
    Args:
        portfolio_config: Base portfolio configuration
        param_ranges: Dict mapping param names to lists of values to sweep
        base_tags: Optional tags to include on all runs
    
    Returns:
        (run_specs, warnings, errors)
        - run_specs: List of RunSpecs for each parameter combination
        - warnings: Any warnings from base option building
        - errors: Any errors (if non-empty, specs may be incomplete)
    """
    if not param_ranges:
        # No sweep, just build one spec
        spec, warnings, errors = build_run_spec_from_portfolio(
            portfolio_config, tags=base_tags or []
        )
        return [spec], warnings, errors
    
    # Build one complete base spec, including immutable data identity, then clone
    # it for each trial so additive audit fields cannot be lost.
    base_spec, warnings, errors = build_run_spec_from_portfolio(
        portfolio_config, tags=base_tags or []
    )
    if errors:
        return [], warnings, errors
    base_opts = base_spec.engine_options

    # Validate sweep params against engine options schema up-front.
    # We intentionally only support sweeping engine options keys here.
    # (Unknown keys would otherwise be silently ignored by the engine.)
    cleaned_value_map: dict[str, dict[Any, Any]] = {}
    warn_set: set[str] = set(warnings or [])
    for pname, vals in param_ranges.items():
        if pname in RESERVED_KEYS:
            return [], list(warn_set), [f"Cannot sweep reserved engine option: '{pname}'"]
        if not isinstance(vals, list) or len(vals) == 0:
            return [], list(warn_set), [f"Sweep param '{pname}' must have at least one value"]
        cleaned_value_map[pname] = {}
        for v in vals:
            clean_one, ws, es = sanitize_engine_options({pname: v}, fill_defaults=False)
            if es:
                return [], list(warn_set), [f"Invalid sweep value for '{pname}': {es[0]}"]
            if ws:
                warn_set.update(ws)
            cleaned_value_map[pname][v] = clean_one.get(pname)
    
    # Generate all param combinations
    param_names = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    
    run_specs = []
    for combo in itertools.product(*param_values):
        raw_param_dict = dict(zip(param_names, combo))
        param_dict = {k: cleaned_value_map[k][v] for k, v in raw_param_dict.items()}
        
        # Clone base options and apply sweep params
        sweep_opts = dict(base_opts)
        sweep_opts.update(param_dict)
        if "commission_rate" in param_dict:  # it sets both fee rates; the 0.0 filled in for them would win over it
            for fee_key in ("entry_fee_rate", "exit_fee_rate"):
                if fee_key not in param_dict and fee_key not in (portfolio_config.engine_options or {}):
                    sweep_opts.pop(fee_key, None)
        conf_warnings, conf_errors = _validate_data_source_option_consistency(portfolio_config.data_source, sweep_opts)
        if conf_warnings:
            warn_set.update(conf_warnings)
        if conf_errors:
            return [], list(warn_set), conf_errors
        
        # Create descriptive tag
        param_str = "_".join(f"{k}{v}" for k, v in param_dict.items())
        tags = list(base_tags or []) + ["sweep", param_str]
        
        spec = base_spec.clone(
            engine_options=sweep_opts,
            tags=tags,
            notes=f"Sweep: {param_dict}",
        )
        run_specs.append(spec)
    
    return run_specs, list(warn_set), errors


def clone_run_spec_for_rerun(
    original_spec: RunSpec,
    portfolio_config: Optional[PortfolioConfig] = None,
) -> tuple[RunSpec, list[str], list[str]]:
    """Clone a run spec for rerun, preserving original engine_options.
    
    If portfolio_config is provided, it will be snapshotted into the new spec.
    Otherwise, the original engine_options are preserved as-is (good for exact rerun).
    
    Args:
        original_spec: The original RunSpec to clone
        portfolio_config: Optional current PortfolioConfig (for "rerun with current config")
    
    Returns:
        (new_spec, warnings, errors)
    """
    if portfolio_config:
        # Rebuild with current portfolio config but preserve any custom overrides
        # that were in the original run's engine_options
        original_opts = original_spec.engine_options or {}
        # Filter out reserved keys since we're rebuilding
        custom_overrides = {k: v for k, v in original_opts.items()
                          if k not in ("use_portfolio_config", "portfolio_config_json", "portfolio_config_path")}
        return build_run_spec_from_portfolio(
            portfolio_config,
            run_overrides=custom_overrides,
            tags=list(original_spec.tags) if original_spec.tags else [],
            notes=original_spec.notes,
        )
    else:
        # Exact clone - just copy everything
        new_spec = original_spec.clone(
            engine_options=dict(original_spec.engine_options) if original_spec.engine_options else {},
            tags=list(original_spec.tags) if original_spec.tags else [],
            notes=original_spec.notes,
        )
        return new_spec, [], []
