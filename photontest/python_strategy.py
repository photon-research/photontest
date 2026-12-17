"""PythonStrategy — base class for hand-coded Python strategies.

Subclass this and implement ``compile_entries()`` + ``evaluate_exit()``.
All other protocol methods have sensible defaults.

Satisfies ``StrategyProtocol`` through structural subtyping — no need
to inherit from the Protocol class.

Example::

    class MyMomentum(PythonStrategy):
        name = "my_momentum"
        side = "long"
        max_positions = 5

        def compile_entries(self, cache):
            ma = cache.extra_matrices["ma_20"]
            return cache.C > ma  # D x N bool

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return bars_held >= 10
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from typing import Any, ClassVar, Mapping, Optional

import numpy as np

from photontest.shared_cache import SharedDataCache


class PythonStrategyContractError(ValueError):
    """Raised when a registered Python strategy violates the public contract."""


class PythonStrategyWorkerError(RuntimeError):
    """A process-isolated Python strategy worker failed."""


class PythonStrategyTimeoutError(PythonStrategyWorkerError):
    """The bounded Python strategy worker exceeded its wall-clock limit."""


class PythonStrategyCancelledError(PythonStrategyWorkerError):
    """The Python strategy worker was cancelled and reaped."""


@dataclass(frozen=True)
class PythonParameter:
    """Small, dependency-free parameter declaration used by the shared registry."""

    type: type
    default: Any
    minimum: float | int | None = None
    maximum: float | int | None = None
    choices: tuple[Any, ...] | None = None
    description: str = ""

    def validate(self, name: str, value: Any) -> Any:
        if self.type is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = float(value)
            if not math.isfinite(value):
                raise PythonStrategyContractError(
                    f"parameter '{name}' must be finite"
                )
        elif self.type is int and isinstance(value, int) and not isinstance(value, bool):
            pass
        elif self.type is bool and isinstance(value, str) and value.strip().casefold() in {"true", "false"}:
            # .pts text has no Boolean type; only the declaration can tell this from a text parameter.
            value = value.strip().casefold() == "true"
        elif not isinstance(value, self.type):
            raise PythonStrategyContractError(
                f"parameter '{name}' must be {self.type.__name__}, got {type(value).__name__}"
            )
        if self.minimum is not None and value < self.minimum:
            raise PythonStrategyContractError(f"parameter '{name}' must be >= {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise PythonStrategyContractError(f"parameter '{name}' must be <= {self.maximum}")
        if self.choices is not None and value not in self.choices:
            raise PythonStrategyContractError(f"parameter '{name}' must be one of {self.choices!r}")
        return value


@dataclass(frozen=True)
class PythonExecutionContract:
    """Immutable execution boundary enforced by the protocol runtime."""

    schema: str
    strategy_id: str
    strategy_version: str
    content_sha256: str
    supported_timeframes: tuple[str, ...]
    warmup_bars: int
    warmup_scope: str
    required_fields: tuple[str, ...]
    optional_indicators: tuple[str, ...]
    callback_error_mode: str
    checkpoint_schema_version: int
    checkpoint_safe: bool
    deterministic: bool
    external_side_effects: bool
    wall_clock_reads: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "content_sha256": self.content_sha256,
            "supported_timeframes": list(self.supported_timeframes),
            # Compatibility name retained for v1 consumers.
            "required_timeframes": list(self.supported_timeframes),
            "warmup_bars": self.warmup_bars,
            "warmup_scope": self.warmup_scope,
            "required_fields": list(self.required_fields),
            "optional_indicators": list(self.optional_indicators),
            "callback_error_mode": self.callback_error_mode,
            "checkpoint_schema_version": self.checkpoint_schema_version,
            "checkpoint_safe": self.checkpoint_safe,
            "deterministic": self.deterministic,
            "external_side_effects": self.external_side_effects,
            "wall_clock_reads": self.wall_clock_reads,
        }


class PythonStrategy:
    """Base class for Python-native strategies.

    Subclass and implement:
      - ``compile_entries(cache) -> np.ndarray``  (D x N bool)
      - ``evaluate_exit(bar, symbol_idx, fill_price, bars_held, arrays) -> bool``

    Override any other ``compile_*`` / ``evaluate_*`` methods as needed.

    **Context-based callback hooks**

    Subclasses may optionally define context-based hooks (not declared on this
    base class on purpose — define them directly on your subclass):

    - ``on_entry(ctx) -> bool`` — per-bar per-symbol entry decision.  When
      defined, completely replaces ``compile_entries``; the signal matrix is
      ignored.  Ranking by ``compile_scores`` still applies.  Performance
      note: O(D×N) Python calls vs one vectorized matrix.
    - ``on_exit(ctx)``
    - ``on_exit_stop(ctx)``
    - ``on_exit_limit(ctx)``
    - ``on_quantity(ctx)``
    - ``on_slippage(ctx)``

    If both ``on_*`` and ``evaluate_*`` versions are defined on a subclass,
    ``on_*`` takes precedence.

    **Indicator requests**

    Override ``indicator_requests()`` to declare indicators your strategy
    needs (e.g. ``["ma_20", "rsi_14"]``).  They are auto-computed into
    ``cache.extra_matrices`` before ``compile_entries`` is called.

    **Context helpers (``ProtocolBarContext``)**

    - ``ctx.prev(name, n=1)`` — value *n* bars ago (``None`` at bar 0).
    - ``ctx.window(name, n)`` — last *n* values (may be < n at start).
    - ``ctx.positions`` — list of ``PositionInfo`` for all open positions
      of this strategy on the current bar.

    **``arrays`` (per-symbol dict for ``evaluate_*``)**

    Passed to ``evaluate_exit``, ``evaluate_exit_stop``, ``evaluate_exit_limit``,
    ``evaluate_quantity``, and ``evaluate_slippage``. One dict per symbol; each
    value is a **1D** history of length ``D`` (number of bars in the cache), not
    ``D x N``.

    - **OHLCV:** keys ``O``, ``H``, ``L``, ``C``, ``V`` are always present, each
      ``np.ndarray`` of shape ``(D,)`` for that symbol's column in the shared
      matrices.
    - **``_dates``:** shape ``(D,)``, calendar timestamps aligned with bar index
      ``bar`` (same ordering as ``cache.all_dates``). Use ``arrays["_dates"][bar]``
      for the current bar's time.
    - **Indicators:** any key from ``cache.extra_matrices`` that could be sliced
      per symbol is also exposed (e.g. ``ma_20`` → shape ``(D,)``), same names as
      in compilation time.
    - **Sharing / mutation:** values are **read-only by convention** — they are
      **views** into shared engine/cache storage. Do not write or resize them;
      changes would corrupt the backtest state.

    **Indexing examples**

    .. code-block:: python

        c_now = arrays["C"][bar]
        c_prev = arrays["C"][bar - 1] if bar > 0 else np.nan
        dt = arrays["_dates"][bar]
    """

    # --- Identity (set at class or instance level) --------------------------
    name: str = "unnamed"
    side: str = "long"
    group: Optional[str] = None

    # Registered-strategy product contract. Legacy direct subclasses continue to
    # work, but only classes with a non-empty strategy_id may enter the registry.
    strategy_id: ClassVar[str] = ""
    strategy_version: ClassVar[str] = "1"
    state_version: ClassVar[int] = 1
    required_timeframes: ClassVar[tuple[str, ...]] = ("1d",)
    warmup_bars: ClassVar[int] = 0
    warmup_scope: ClassVar[str] = "per_symbol"
    required_fields: ClassVar[tuple[str, ...]] = ("O", "H", "L", "C", "V")
    callback_error_mode: ClassVar[str] = "fail_run"
    checkpoint_schema_version: ClassVar[int] = 1
    checkpoint_safe: ClassVar[bool] = False
    external_side_effects: ClassVar[bool] = False
    wall_clock_reads: ClassVar[bool] = False
    signal_timing: ClassVar[str] = "bar_close"
    decision_timing: ClassVar[str] = "next_bar_open"
    position_mode: ClassVar[str] = "orders"
    entry_time: ClassVar[str] = "next_open"
    exit_time: ClassVar[str] = "next_open"
    parameter_schema: ClassVar[Mapping[str, PythonParameter]] = {}
    deterministic: ClassVar[bool] = True
    seed_parameter: ClassVar[str | None] = "seed"
    trusted_local_unsandboxed: ClassVar[bool] = True

    # --- Portfolio parameters -----------------------------------------------
    max_positions: int = 5
    max_setups: int | str | None = None
    qty_type: str = "percent"
    quantity: float = 0.2

    def __init__(self, **parameters: Any) -> None:
        schema = dict(self.parameter_schema)
        unknown = sorted(set(parameters) - set(schema))
        if unknown:
            raise PythonStrategyContractError(f"unknown parameter(s): {', '.join(unknown)}")
        validated: dict[str, Any] = {}
        for key, declaration in schema.items():
            validated[key] = declaration.validate(key, parameters.get(key, declaration.default))
            setattr(self, key, validated[key])
        self._python_parameters = validated
        self._python_state: dict[str, Any] = {}

    @property
    def parameters(self) -> dict[str, Any]:
        """Return a copy of the validated parameters used for this instance."""
        return dict(getattr(self, "_python_parameters", {}))

    @classmethod
    def code_identity(cls) -> str:
        """Content identity for provenance and checkpoint compatibility."""
        try:
            source = inspect.getsource(cls)
        except (OSError, TypeError):
            source = f"{cls.__module__}.{cls.__qualname__}:{cls.strategy_version}"
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    @classmethod
    def contract(cls) -> dict[str, Any]:
        """Return and validate the stable, JSON-serializable strategy contract."""
        if not cls.strategy_id or cls.strategy_id.strip() != cls.strategy_id:
            raise PythonStrategyContractError("registered strategy must declare a stable strategy_id")
        execution = cls.execution_contract()
        payload = execution.to_dict()
        schema = {
            key: {
                "type": declaration.type.__name__,
                "default": declaration.default,
                "minimum": declaration.minimum,
                "maximum": declaration.maximum,
                "choices": list(declaration.choices) if declaration.choices is not None else None,
                "description": declaration.description,
            }
            for key, declaration in cls.parameter_schema.items()
        }
        payload.update({
            "parameter_schema": schema,
            "seed_parameter": cls.seed_parameter,
            "signal_timing": cls.signal_timing,
            "decision_timing": cls.decision_timing,
            "state_version": cls.state_version,
            "execution_boundary": "canonical_engine_order_account_lifecycle",
            "direct_fill_or_account_mutation": False,
            "exception_policy": "fail_run_without_publishing_partial_result",
            "cancellation_policy": "cooperative_run_cancellation",
            "trust": "trusted_local_unsandboxed",
            "live_support": "unsupported_until_separately_certified",
            "position_mode": cls.position_mode,
            "target_hook": "compile_targets" if cls.position_mode == "target" else None,
        })
        json.dumps(payload, sort_keys=True)
        return payload

    @classmethod
    def execution_contract(cls) -> PythonExecutionContract:
        """Return the validated runtime contract used by the engine preflight."""
        if cls.position_mode not in {"orders", "target"}:
            raise PythonStrategyContractError("position_mode must be 'orders' or 'target'")
        if cls.position_mode == "target":
            if cls.entry_time != cls.exit_time:
                raise PythonStrategyContractError(
                    "target entry_time and exit_time must match"
                )
            if cls.qty_type not in {"shares", "value", "money", "percent", "weight", "fraction"}:
                raise PythonStrategyContractError(
                    f"unsupported target qty_type {cls.qty_type!r}"
                )
        if cls.state_version < 1 or cls.warmup_bars < 0:
            raise PythonStrategyContractError("state_version must be >= 1 and warmup_bars >= 0")
        if not cls.required_timeframes or any(not str(v).strip() for v in cls.required_timeframes):
            raise PythonStrategyContractError("required_timeframes must contain at least one timeframe")
        if not cls.deterministic and not cls.seed_parameter:
            raise PythonStrategyContractError(
                "non-deterministic strategies must declare the parameter that controls their seed"
            )
        if cls.warmup_scope not in {"global", "per_symbol"}:
            raise PythonStrategyContractError("warmup_scope must be 'global' or 'per_symbol'")
        if not cls.required_fields or any(not str(v).strip() for v in cls.required_fields):
            raise PythonStrategyContractError("required_fields must contain non-empty field names")
        if cls.callback_error_mode not in {"fail_run", "diagnostic_continue"}:
            raise PythonStrategyContractError(
                "callback_error_mode must be 'fail_run' or 'diagnostic_continue'"
            )
        if cls.checkpoint_schema_version < 1:
            raise PythonStrategyContractError("checkpoint_schema_version must be >= 1")
        if cls.checkpoint_safe and (
            not cls.deterministic or cls.external_side_effects or cls.wall_clock_reads
        ):
            raise PythonStrategyContractError(
                "checkpoint_safe requires deterministic callbacks without external side effects or wall-clock reads"
            )
        runtime_strategy_id = cls.strategy_id or f"unregistered:{cls.__module__}.{cls.__qualname__}"
        return PythonExecutionContract(
            schema="photontest.python-execution-contract.v1",
            strategy_id=runtime_strategy_id,
            strategy_version=cls.strategy_version,
            content_sha256=cls.code_identity(),
            supported_timeframes=tuple(str(v).strip().lower() for v in cls.required_timeframes),
            warmup_bars=int(cls.warmup_bars),
            warmup_scope=cls.warmup_scope,
            required_fields=tuple(str(v).strip() for v in cls.required_fields),
            optional_indicators=(),
            callback_error_mode=cls.callback_error_mode,
            checkpoint_schema_version=int(cls.checkpoint_schema_version),
            checkpoint_safe=bool(cls.checkpoint_safe),
            deterministic=bool(cls.deterministic),
            external_side_effects=bool(cls.external_side_effects),
            wall_clock_reads=bool(cls.wall_clock_reads),
        )

    def get_state(self) -> dict[str, Any]:
        """Return strategy-owned serializable state (engine account state is separate)."""
        return dict(getattr(self, "_python_state", {}))

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore strategy-owned state after checkpoint identity validation."""
        self._python_state = dict(state)

    def checkpoint(self) -> dict[str, Any]:
        """Create a versioned checkpoint tied to strategy code and parameters."""
        payload = {
            "schema": "photontest.python-strategy-state.v1",
            "strategy_id": type(self).strategy_id,
            "strategy_version": type(self).strategy_version,
            "content_sha256": type(self).code_identity(),
            "state_version": type(self).state_version,
            "parameters": self.parameters,
            "state": self.get_state(),
        }
        try:
            json.dumps(payload, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise PythonStrategyContractError(f"strategy state is not JSON serializable: {exc}") from exc
        return payload

    def restore_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore a checkpoint, rejecting future versions and identity mismatches."""
        expected = type(self).contract()
        if checkpoint.get("schema") != "photontest.python-strategy-state.v1":
            raise PythonStrategyContractError("unsupported Python strategy state schema")
        if int(checkpoint.get("state_version", 0)) > type(self).state_version:
            raise PythonStrategyContractError("checkpoint state version is newer than this strategy")
        checks = {
            "strategy_id": expected["strategy_id"],
            "strategy_version": expected["strategy_version"],
            "content_sha256": expected["content_sha256"],
            "parameters": self.parameters,
        }
        for key, value in checks.items():
            if checkpoint.get(key) != value:
                raise PythonStrategyContractError(f"checkpoint {key} does not match this strategy")
        self.set_state(dict(checkpoint.get("state") or {}))

    # --- Required (must override) -------------------------------------------

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        """Return D x N boolean matrix of entry signals.

        Must be overridden by subclasses.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement compile_entries()"
        )

    def compile_targets(self, context: Any) -> Mapping[str, float]:
        """Return one signed target scalar for each managed symbol in target mode."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement compile_targets()"
        )

    def evaluate_exit(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> bool:
        """Should we exit this position on this bar?

        Must be overridden by subclasses.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement evaluate_exit()"
        )

    # --- Defaults (override if needed) --------------------------------------

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        """Default: all entry candidates scored equally (1.0)."""
        D, N = cache.C.shape
        return np.ones((D, N), dtype=np.float32)

    def compile_entry_limits(self, cache: SharedDataCache) -> np.ndarray | None:
        """Default: no entry limit orders."""
        return None

    def compile_entry_stops(self, cache: SharedDataCache) -> np.ndarray | None:
        """Default: no entry stop orders."""
        return None

    def evaluate_exit_stop(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Default: no stop loss."""
        return None

    def evaluate_exit_limit(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Default: no profit target."""
        return None

    def evaluate_quantity(
        self,
        bar: int,
        symbol_idx: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Default: use static qty_type/quantity."""
        return None

    def evaluate_slippage(
        self,
        bar: int,
        symbol_idx: int,
        fill_price: float,
        bars_held: int,
        arrays: dict[str, np.ndarray],
    ) -> float | None:
        """Default: no slippage."""
        return None

    def indicator_requests(self) -> list[str]:
        """Return indicator names this strategy needs (e.g. ``["ma_20", "rsi_14"]``).

        Names follow the ``{family}_{period}`` convention used by
        the indicator cache (``indicators_v2``) — e.g. ``"ma_20"``, ``"atr_14"``,
        ``"highest_H_252"``.  Unknown names raise ``ValueError`` at
        compile time.
        """
        return []
