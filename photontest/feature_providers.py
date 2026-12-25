from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import inspect
import json
from typing import Any, Callable, Mapping

import numpy as np


SUPPORTED_FEATURE_PROVIDER_LIVE_SUPPORT = frozenset({"supported", "backtest_only"})
_CORE_MATRIX_NAMES = frozenset({"O", "H", "L", "C", "V"})


class FeatureProviderError(ValueError):
    """Raised when a feature provider declaration or execution is invalid."""


class FeatureProviderCompatibilityError(FeatureProviderError):
    """Raised when the legacy custom_matrices compatibility bridge fails."""

    def __init__(self, spec: "NormalizedFeatureProviderSpec", message: str) -> None:
        super().__init__(message)
        self.spec = spec


@dataclass(frozen=True, slots=True)
class NormalizedFeatureProviderSpec:
    builder_path: str
    source: str
    config: dict[str, Any] = field(default_factory=dict)
    compatibility_mode: bool = False


@dataclass(frozen=True, slots=True)
class FeatureProviderDefinition:
    name: str
    outputs: tuple[str, ...]
    compute: Callable[..., Mapping[str, Any]] = field(repr=False, compare=False)
    live_support: str = "supported"
    history_bars_required: int = 0
    external_dependencies: tuple[str, ...] = ()
    #: why ``live_support`` is not "supported", for the refusal in live
    live_reason: str = ""


@dataclass(frozen=True, slots=True)
class LoadedFeatureProvider:
    spec: NormalizedFeatureProviderSpec
    definition: FeatureProviderDefinition


def _call_builder(builder: Callable[..., Any], config: Mapping[str, Any]) -> Any:
    signature = inspect.signature(builder)
    params = list(signature.parameters.values())
    accepts_args = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    positional = [
        param
        for param in params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if accepts_args or accepts_kwargs or positional:
        return builder(dict(config))
    return builder()


def _call_compute(
    compute: Callable[..., Any],
    cache: Any,
    matrices: Mapping[str, np.ndarray],
    context: Mapping[str, Any],
) -> Any:
    signature = inspect.signature(compute)
    params = list(signature.parameters.values())
    accepts_args = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
    positional = [
        param
        for param in params
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if accepts_args or len(positional) >= 3:
        return compute(cache, matrices, context)
    if len(positional) == 2:
        return compute(cache, matrices)
    if len(positional) == 1:
        return compute(cache)
    return compute()


def _coerce_tuple_of_strings(raw: Any, *, field_name: str, allow_empty: bool) -> tuple[str, ...]:
    if raw is None:
        values: list[str] = []
    elif isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, (list, tuple, set)):
        values = [str(item).strip() for item in raw]
    else:
        raise FeatureProviderError(f"{field_name} must be a string or sequence of strings")
    cleaned = tuple(item for item in values if item)
    if not allow_empty and not cleaned:
        raise FeatureProviderError(f"{field_name} must be non-empty")
    if len(set(cleaned)) != len(cleaned):
        raise FeatureProviderError(f"{field_name} contains duplicates")
    return cleaned


def _coerce_provider_definition(raw: Any, spec: NormalizedFeatureProviderSpec) -> FeatureProviderDefinition:
    if isinstance(raw, FeatureProviderDefinition):
        definition = raw
    elif isinstance(raw, Mapping):
        compute = raw.get("compute")
        if not callable(compute):
            raise FeatureProviderError(f"feature provider {spec.builder_path} must expose a callable compute function")
        definition = FeatureProviderDefinition(
            name=str(raw.get("name") or "").strip() or spec.builder_path,
            outputs=_coerce_tuple_of_strings(
                raw.get("outputs"),
                field_name=f"{spec.builder_path}.outputs",
                allow_empty=spec.compatibility_mode,
            ),
            live_support=str(raw.get("live_support") or "supported").strip().lower() or "supported",
            history_bars_required=int(raw.get("history_bars_required") or 0),
            external_dependencies=_coerce_tuple_of_strings(
                raw.get("external_dependencies"),
                field_name=f"{spec.builder_path}.external_dependencies",
                allow_empty=True,
            ),
            compute=compute,
        )
    else:
        raise FeatureProviderError(f"feature provider builder {spec.builder_path} returned unsupported type {type(raw).__name__}")
    if not definition.name.strip():
        raise FeatureProviderError(f"feature provider {spec.builder_path} must declare a non-empty name")
    if definition.live_support not in SUPPORTED_FEATURE_PROVIDER_LIVE_SUPPORT:
        supported = ", ".join(sorted(SUPPORTED_FEATURE_PROVIDER_LIVE_SUPPORT))
        raise FeatureProviderError(
            f"feature provider {spec.builder_path} live_support must be one of: {supported}"
        )
    if int(definition.history_bars_required) < 0:
        raise FeatureProviderError(f"feature provider {spec.builder_path} history_bars_required must be >= 0")
    if spec.compatibility_mode and definition.outputs:
        raise FeatureProviderCompatibilityError(
            spec,
            f"custom_matrices compatibility callable {spec.builder_path} must not declare static outputs",
        )
    if (not spec.compatibility_mode) and (not definition.outputs):
        raise FeatureProviderError(f"feature provider {spec.builder_path} must declare at least one output name")
    return definition


def _load_callable(path: str) -> Callable[..., Any]:
    if ":" not in path:
        raise FeatureProviderError(f"feature provider path {path!r} must be module:function")
    module_path, func_name = path.rsplit(":", 1)
    module = importlib.import_module(module_path)
    loaded = getattr(module, func_name)
    if not callable(loaded):
        raise FeatureProviderError(f"feature provider path {path!r} does not resolve to a callable")
    return loaded


def recorded_config(spec: NormalizedFeatureProviderSpec) -> dict[str, Any]:
    """The spec's config as a run records it: JSON, a ``t.book(...)`` record under ``tree`` as its outline."""
    from photontest.columns import is_book

    config = dict(spec.config)
    if is_book(config.get("tree")):
        from photontest.tree import describe

        config["tree"] = describe(config["tree"])
    return config


def _normalize_json_config(raw: Any, *, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise FeatureProviderError(f"{field_name} must be a dict")
    config = dict(raw)
    from photontest.columns import is_book

    # pt.weights of a book built in this process carries the t.book(...) record itself, the one value that is no JSON
    checked = {**config, "tree": None} if is_book(config.get("tree")) else config
    try:
        json.dumps(checked, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except Exception as exc:  # pragma: no cover
        raise FeatureProviderError(f"{field_name} must be JSON-serializable") from exc
    return config


def normalize_feature_provider_specs(options: Mapping[str, Any] | None) -> list[NormalizedFeatureProviderSpec]:
    opts = options or {}
    normalized: list[NormalizedFeatureProviderSpec] = []

    raw_feature_providers = opts.get("feature_providers", [])
    if raw_feature_providers in (None, ""):
        raw_feature_providers = []
    elif isinstance(raw_feature_providers, (str, Mapping)):
        raw_feature_providers = [raw_feature_providers]
    elif not isinstance(raw_feature_providers, (list, tuple)):
        raise FeatureProviderError("feature_providers must be a list of strings or dicts")

    for index, raw_spec in enumerate(raw_feature_providers):
        if isinstance(raw_spec, str):
            path = raw_spec.strip()
            config: dict[str, Any] = {}
        elif isinstance(raw_spec, Mapping):
            path = str(raw_spec.get("path") or raw_spec.get("builder") or "").strip()
            config = _normalize_json_config(raw_spec.get("config"), field_name=f"feature_providers[{index}].config")
            # Live preparations and Learn audits run through the backtest engine. Resolve the default on
            # the normalized copy so both cores, shared outputs and run notes see the same check setting.
            if opts.get("check_columns") or opts.get("learn_audit") is not None:
                from photontest.columns import SCRIPT_COLUMN_BUILDER

                if path == SCRIPT_COLUMN_BUILDER and config.get("causal_check") is None:
                    config["causal_check"] = "on"
        else:
            raise FeatureProviderError(f"feature_providers[{index}] must be a string or dict")
        if not path:
            raise FeatureProviderError(f"feature_providers[{index}] requires a non-empty path")
        normalized.append(
            NormalizedFeatureProviderSpec(
                builder_path=path,
                source="feature_providers",
                config=config,
                compatibility_mode=False,
            )
        )

    raw_custom_matrices = opts.get("custom_matrices", [])
    if raw_custom_matrices in (None, ""):
        raw_custom_matrices = []
    elif isinstance(raw_custom_matrices, str):
        raw_custom_matrices = [raw_custom_matrices]
    elif not isinstance(raw_custom_matrices, (list, tuple, set)):
        raise FeatureProviderError("custom_matrices must be a sequence of module:function strings")

    for index, raw_spec in enumerate(raw_custom_matrices):
        path = str(raw_spec or "").strip()
        if not path:
            raise FeatureProviderCompatibilityError(
                NormalizedFeatureProviderSpec(builder_path="", source="custom_matrices", compatibility_mode=True),
                f"custom_matrices[{index}] requires a non-empty path",
            )
        normalized.append(
            NormalizedFeatureProviderSpec(
                builder_path=path,
                source="custom_matrices",
                config={},
                compatibility_mode=True,
            )
        )
    return normalized


def load_feature_providers(
    specs: list[NormalizedFeatureProviderSpec],
    *,
    engine_mode: str,
) -> list[LoadedFeatureProvider]:
    loaded: list[LoadedFeatureProvider] = []
    declared_outputs: set[str] = set()
    for spec in specs:
        try:
            loaded_obj = _load_callable(spec.builder_path)
            if spec.compatibility_mode:
                definition = _coerce_provider_definition(
                    {
                        "name": spec.builder_path,
                        "outputs": (),
                        "live_support": "supported",
                        "history_bars_required": 0,
                        "external_dependencies": (),
                        "compute": loaded_obj,
                    },
                    spec,
                )
            else:
                definition = _coerce_provider_definition(_call_builder(loaded_obj, spec.config), spec)
        except FeatureProviderCompatibilityError:
            raise
        except Exception as exc:
            if spec.compatibility_mode:
                raise FeatureProviderCompatibilityError(spec, str(exc)) from exc
            raise FeatureProviderError(str(exc)) from exc
        if engine_mode == "live" and definition.live_support != "supported":
            raise FeatureProviderError(
                f"feature provider {definition.name} ({spec.builder_path}) is declared as {definition.live_support!r} "
                "and is not live-safe" + (f": {definition.live_reason}" if definition.live_reason else "")
            )
        for output_name in definition.outputs:
            if output_name in _CORE_MATRIX_NAMES:
                raise FeatureProviderError(
                    f"feature provider {spec.builder_path} output {output_name!r} collides with a reserved core matrix name"
                )
            if output_name in declared_outputs:
                raise FeatureProviderError(
                    f"feature provider output {output_name!r} is declared more than once"
                )
            declared_outputs.add(output_name)
        loaded.append(LoadedFeatureProvider(spec=spec, definition=definition))
    return loaded


def collect_declared_feature_output_names(providers: list[LoadedFeatureProvider]) -> set[str]:
    return {
        output_name
        for provider in providers
        for output_name in provider.definition.outputs
    }


def max_feature_provider_history_bars(providers: list[LoadedFeatureProvider]) -> int:
    if not providers:
        return 0
    return max(int(provider.definition.history_bars_required) for provider in providers)


def feature_provider_contract_entries(providers: list[LoadedFeatureProvider]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for provider in providers:
        entries.append(
            {
                "source": provider.spec.source,
                "builder_path": provider.spec.builder_path,
                "provider_name": provider.definition.name,
                "declared_outputs": list(provider.definition.outputs),
                "live_support": provider.definition.live_support,
                "history_bars_required": int(provider.definition.history_bars_required),
                "external_dependencies": list(provider.definition.external_dependencies),
                "config": recorded_config(provider.spec),
                "compatibility_mode": bool(provider.spec.compatibility_mode),
            }
        )
    return entries


def compute_feature_providers(
    providers: list[LoadedFeatureProvider],
    cache: Any,
    matrices: Mapping[str, np.ndarray],
    *,
    engine_mode: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    if not providers:
        return {}, []
    close_matrix = matrices.get("C")
    if not isinstance(close_matrix, np.ndarray) or close_matrix.ndim != 2:
        raise FeatureProviderError("feature providers require a 2D close matrix in context")
    expected_shape = close_matrix.shape
    merged_matrices: dict[str, np.ndarray] = dict(matrices)
    emitted_outputs: dict[str, np.ndarray] = {}
    provenance: list[dict[str, Any]] = []
    # One run's memo: script columns of the same function and parameters evaluate once, their look-ahead check
    # compares the outputs this run's specs read, and none takes another provider's output as an input.
    shared: dict[Any, Any] = {"provider_specs": tuple(provider.spec for provider in providers),
                              "provider_outputs": frozenset(name for provider in providers
                                                            for name in provider.definition.outputs)}
    for provider in providers:
        context = {
            "shared": shared,
            "engine_mode": engine_mode,
            "options": dict(options or {}),
            "provider_name": provider.definition.name,
            "builder_path": provider.spec.builder_path,
            "provider_config": dict(provider.spec.config),
            "provider_source": provider.spec.source,
            "history_bars_required": int(provider.definition.history_bars_required),
        }
        expected_outputs = set(provider.definition.outputs)
        for output_name in expected_outputs:
            if output_name in merged_matrices:
                raise FeatureProviderError(
                    f"feature provider {provider.spec.builder_path} output {output_name!r} collides with an existing matrix"
                )
        try:
            raw_outputs = _call_compute(provider.definition.compute, cache, merged_matrices, context)
        except Exception as exc:
            if provider.spec.compatibility_mode:
                raise FeatureProviderCompatibilityError(provider.spec, str(exc)) from exc
            if isinstance(exc, FeatureProviderError):
                from photontest.columns import is_script_column_spec

                if is_script_column_spec(provider):
                    raise  # A script column's own message already names its Data item.
            raise FeatureProviderError(
                f"feature provider {provider.spec.builder_path} failed: {exc}"
            ) from exc
        if not isinstance(raw_outputs, Mapping):
            if provider.spec.compatibility_mode:
                raise FeatureProviderCompatibilityError(
                    provider.spec,
                    f"custom_matrices compatibility callable {provider.spec.builder_path} must return a dict",
                )
            raise FeatureProviderError(f"feature provider {provider.spec.builder_path} must return a dict of matrices")
        returned_names = {str(name) for name in raw_outputs.keys()}
        if expected_outputs and returned_names != expected_outputs:
            raise FeatureProviderError(
                f"feature provider {provider.spec.builder_path} returned outputs {sorted(returned_names)!r} "
                f"but declared {sorted(expected_outputs)!r}"
            )
        if not returned_names:
            raise FeatureProviderError(f"feature provider {provider.spec.builder_path} returned no outputs")
        validated_outputs: dict[str, np.ndarray] = {}
        for output_name, raw_value in raw_outputs.items():
            name = str(output_name)
            if name in merged_matrices or name in validated_outputs:
                raise FeatureProviderError(
                    f"feature provider {provider.spec.builder_path} output {name!r} collides with an existing matrix"
                )
            arr = np.asarray(raw_value)
            if arr.ndim != 2 or arr.shape != expected_shape:
                raise FeatureProviderError(
                    f"feature provider {provider.spec.builder_path} output {name!r} shape {arr.shape} "
                    f"does not match {expected_shape}"
                )
            if not (arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.number)):
                raise FeatureProviderError(
                    f"feature provider {provider.spec.builder_path} output {name!r} must be numeric or bool"
                )
            validated_outputs[name] = arr
        merged_matrices.update(validated_outputs)
        emitted_outputs.update(validated_outputs)
        provenance.append(
            {
                "builder_path": provider.spec.builder_path,
                "provider_name": provider.definition.name,
                "source": provider.spec.source,
                "compatibility_mode": bool(provider.spec.compatibility_mode),
                "output_names": sorted(validated_outputs.keys()),
                "live_support": provider.definition.live_support,
                "history_bars_required": int(provider.definition.history_bars_required),
                "external_dependencies": list(provider.definition.external_dependencies),
                "config": recorded_config(provider.spec),
            }
        )
    return emitted_outputs, provenance


__all__ = [
    "FeatureProviderCompatibilityError",
    "FeatureProviderDefinition",
    "FeatureProviderError",
    "LoadedFeatureProvider",
    "NormalizedFeatureProviderSpec",
    "SUPPORTED_FEATURE_PROVIDER_LIVE_SUPPORT",
    "collect_declared_feature_output_names",
    "compute_feature_providers",
    "feature_provider_contract_entries",
    "load_feature_providers",
    "max_feature_provider_history_bars",
    "normalize_feature_provider_specs",
]