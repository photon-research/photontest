"""Python strategies on the main engine (order mode and target mode).

``run_backtest_protocol`` accepts ``StrategyProtocol`` instances (``PythonStrategy``
subclasses or ``DSLStrategyAdapter`` wrappers) and runs them on the one engine:

- All-DSL portfolios unwrap to their ``AdvancedStrategy`` and run through
  ``run_backtest_advanced_fast``.
- Python portfolios compile one placeholder ``AdvancedStrategy`` per Python strategy and
  run ``compile_portfolio`` / ``run_simulation`` / ``build_results`` like any strategy.
  Target mode calls ``compile_targets`` at each decision boundary. Order mode feeds the
  strategy's ``compile_*`` matrices in as reserved columns (entry setup, score, entry
  limit and stop) and the driver asks a ``PythonOrderHooks`` adapter for the
  position-dependent decisions: ``on_exit``/``evaluate_exit``, exit stop and limit
  levels, quantity, slippage and ``on_entry``. Fills, sizing, costs, cash and results
  are the engine's.
- Mixed DSL/Python portfolios are refused.

Python hooks run on the Python loop only: the compiled core and the Rust glue refuse
portfolios that carry them.
"""
from __future__ import annotations

import copy
import multiprocessing as mp
import time
import traceback
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import pandas as pd

from photontest.account_models import (
    AccountCapabilityRequest,
    AccountModelError,
    instrument_metadata_identity,
    resolve_account_capabilities,
)
from photontest.bar_context import compute_session_ids
from photontest.dsl_strategy_adapter import DSLStrategyAdapter
from photontest.engine.group_limits import unkept_group_limits
from photontest.engine.options import (
    refuse_point_value_conflict,
    resolve_backtest_point_value,
    resolve_cache_build_options,
    validate_photon_options,
)
from photontest.engine.rust import dispatch
from photontest.python_strategy import (
    PythonStrategy,
    PythonStrategyCancelledError,
    PythonStrategyContractError,
    PythonStrategyTimeoutError,
    PythonStrategyWorkerError,
)
from photontest.result_contract import build_temporal_contract
from photontest.shared_cache import SharedDataCache
from photontest.strategy_protocol import PositionInfo, ProtocolBarContext, StrategyProtocol
from photontest.timeframe import make_timeframe_config

__all__ = ["PythonOrderHooks", "run_backtest_protocol"]

# Options read by this wrapper only; the engine never sees them.
_PROTOCOL_ONLY_KEYS = frozenset({
    "python_worker_boundary",
    "python_worker_timeout_seconds",
    "python_cancel_event",
    "strict_protocol_errors",
})


# ---------------------------------------------------------------------------
# Hook adapter (the driver calls these for order-mode Python strategies)
# ---------------------------------------------------------------------------


def _overrides(protocol: Any, hook_name: str, legacy_name: str) -> bool:
    """True when the strategy defines the context hook or overrides the legacy method."""
    if callable(getattr(protocol, hook_name, None)):
        return True
    legacy = getattr(type(protocol), legacy_name, None)
    if legacy is None:
        return False
    return legacy is not getattr(PythonStrategy, legacy_name, None)


class PythonOrderHooks:
    """Bridge from the engine's per-position decisions to a Python order strategy.

    ``bar`` is always the bar whose data the decision reads (the engine's formula bar for
    exits, levels, quantity and entries; the fill bar for slippage). ``bars_held`` keeps
    the Python contract: the entry bar counts as 1, so ``bar - entry_bar + 1``; a level
    priced for the entry bar itself (before the position existed) sees 0.
    """

    python_order_hooks = True

    def __init__(
        self,
        protocol: Any,
        *,
        cache: SharedDataCache,
        point_values: np.ndarray,
        strict: bool,
    ) -> None:
        self.protocol = protocol
        self.name = str(protocol.name)
        self.side = str(protocol.side)
        self.strict = bool(strict)
        self.symbols = [str(symbol) for symbol in cache.symbols]
        self.dates = list(pd.DatetimeIndex(pd.to_datetime(cache.all_dates)))
        self.close = np.asarray(cache.C, dtype=np.float64)
        self.point_values = np.asarray(point_values, dtype=np.float64)
        self.arrays = [_build_symbol_arrays(cache, j) for j in range(len(self.symbols))]
        self.on_entry = getattr(protocol, "on_entry", None)
        self.on_entry = self.on_entry if callable(self.on_entry) else None
        self.has_exit_stop = _overrides(protocol, "on_exit_stop", "evaluate_exit_stop")
        self.has_exit_limit = _overrides(protocol, "on_exit_limit", "evaluate_exit_limit")
        self.has_quantity = _overrides(protocol, "on_quantity", "evaluate_quantity")
        self.has_slippage = _overrides(protocol, "on_slippage", "evaluate_slippage")
        # (D, N) warmup/required-field eligibility for on_entry (set by the run).
        self.eligibility: np.ndarray | None = None
        # The book at the last completed close: positions (j, fill price, entry bar, signed
        # shares), account equity and cash. Decisions made at that close (``bar == book_bar``)
        # see this book, never a later fill or the next bar's open.
        self.book_bar = -1
        self.book: list[tuple[int, float, int, float]] = []
        self.book_equity = np.nan
        self.book_cash = np.nan
        self._book_positions: list[PositionInfo] | None = None

    def record_close_book(self, bar: int, positions: list[tuple[int, float, int, float]],
                          equity: float, cash: float) -> None:
        self.book_bar = int(bar)
        self.book = positions
        self.book_equity = float(equity)
        self.book_cash = float(cash)
        self._book_positions = None  # built on first use

    # -- context ------------------------------------------------------------

    def _bars_held(self, state: Any, si: int, j: int, bar: int) -> int:
        entry = int(state.entry_bar_idx[si, j])
        if entry < 0:
            return int(state.bars_held[si, j])
        return max(0, int(bar) - entry + 1)

    def _unrealized(self, shares: float, fill_price: float, bar: int, j: int) -> float:
        close = float(self.close[bar, j]) if 0 <= bar < len(self.close) else np.nan
        if shares == 0.0 or not np.isfinite(fill_price) or not np.isfinite(close):
            return 0.0
        return float(shares * (close - fill_price) * self.point_values[j])

    def _signed_shares(self, state: Any, si: int, j: int) -> float:
        shares = abs(float(state.shares[si, j]))
        return -shares if self.side == "short" else shares

    def _positions(self, state: Any, si: int, bar: int) -> list[PositionInfo]:
        if int(bar) == self.book_bar:
            if self._book_positions is None:
                self._book_positions = self._position_infos(self.book, bar)
            return list(self._book_positions)
        # a fill-bar decision (slippage) sees the live book
        return self._position_infos(
            [
                (int(j), float(state.fill_price[si, j]), int(state.entry_bar_idx[si, j]),
                 self._signed_shares(state, si, int(j)))
                for j in np.flatnonzero(state.active[si])
            ],
            bar,
        )

    def _position_infos(self, book: list[tuple[int, float, int, float]], bar: int) -> list[PositionInfo]:
        return [
            PositionInfo(
                symbol=self.symbols[j],
                symbol_idx=j,
                fill_price=fill,
                bars_held=max(0, int(bar) - entry + 1) if entry >= 0 else 0,
                unrealized_pnl=self._unrealized(shares, fill, bar, j),
                side=self.side,
            )
            for j, fill, entry, shares in book
        ]

    def _ctx(self, state: Any, si: int, bar: int, j: int, *, fill_price: float,
             bars_held: int, shares: float, equity: float, cash: float) -> ProtocolBarContext:
        positions = self._positions(state, si, bar)
        if int(bar) == self.book_bar:
            equity, cash = self.book_equity, self.book_cash
        return ProtocolBarContext(
            bar=int(bar),
            date=self.dates[bar] if 0 <= bar < len(self.dates) else pd.Timestamp("1970-01-01"),
            symbol_idx=int(j),
            symbol=self.symbols[j],
            side=self.side,
            arrays=self.arrays[j],
            fill_price=float(fill_price),
            bars_held=int(bars_held),
            unrealized_pnl=(
                0.0 if bars_held <= 0 else self._unrealized(shares, float(fill_price), bar, j)
            ),
            equity=float(equity),
            cash=float(cash),
            num_active_positions=len(positions),
            positions=positions,
        )

    def _call(self, hook_name: str, legacy_name: str, legacy_args: tuple, ctx: ProtocolBarContext):
        hook = getattr(self.protocol, hook_name, None)
        if callable(hook):
            return hook(ctx)
        return getattr(self.protocol, legacy_name)(*legacy_args)

    def _number(self, value: Any, label: str, default: float | None) -> float | None:
        if value is None:
            return default
        number = float(value)
        if not np.isfinite(number):
            if self.strict:
                raise PythonStrategyContractError(f"{label} returned a non-finite value")
            return default
        return number

    # -- decisions ----------------------------------------------------------

    def exit_signal(self, state: Any, si: int, bar: int, j: int, *, fill_price: float,
                    equity: float, cash: float) -> bool:
        held = self._bars_held(state, si, j, bar)
        shares = self._signed_shares(state, si, j)
        if int(bar) == self.book_bar:
            # a decision at the book's close reads its own position there too, as the rest of its
            # book: a split at this open has already changed the live shares and basis
            own = next((item for item in self.book if item[0] == int(j)), None)
            if own is not None:
                fill_price, shares = own[1], own[3]
        try:
            ctx = self._ctx(state, si, bar, j, fill_price=fill_price, bars_held=held,
                            shares=shares, equity=equity, cash=cash)
            return bool(self._call("on_exit", "evaluate_exit",
                                   (bar, j, float(fill_price), held, self.arrays[j]), ctx))
        except Exception:
            if self.strict:
                raise
            return False

    def exit_level(self, family: str, state: Any, si: int, bar: int, j: int, *,
                   fill_price: float, bars_held: int | None, equity: float,
                   cash: float) -> float | None:
        held = self._bars_held(state, si, j, bar) if bars_held is None else int(bars_held)
        hook_name, legacy_name = (
            ("on_exit_stop", "evaluate_exit_stop") if family == "stop"
            else ("on_exit_limit", "evaluate_exit_limit")
        )
        shares = self._signed_shares(state, si, j)
        if int(bar) == self.book_bar:
            # 8b C: a level set at the book's close reads its own held position there (a split at this open has
            # already changed the live shares and basis); the driver converts the level to this bar's units
            own = next((item for item in self.book if item[0] == int(j)), None)
            if own is not None:
                fill_price, shares = own[1], own[3]
        try:
            ctx = self._ctx(state, si, bar, j, fill_price=fill_price, bars_held=held,
                            shares=shares, equity=equity, cash=cash)
            value = self._call(hook_name, legacy_name,
                               (bar, j, float(fill_price), held, self.arrays[j]), ctx)
            return self._number(value, hook_name, None)
        except Exception:
            if self.strict:
                raise
            return None

    def quantity(self, state: Any, si: int, bar: int, j: int, *, equity: float,
                 cash: float) -> float | None:
        """Absolute share count, or None for the strategy's static quantity."""
        try:
            ctx = self._ctx(state, si, bar, j, fill_price=0.0, bars_held=0, shares=0.0,
                            equity=equity, cash=cash)
            value = self._call("on_quantity", "evaluate_quantity", (bar, j, self.arrays[j]), ctx)
            number = self._number(value, "on_quantity/evaluate_quantity", None)
            return None if number is None else abs(number)
        except Exception:
            if self.strict:
                raise
            return None

    def slippage(self, state: Any, si: int, bar: int, j: int, *, price: float, is_entry: bool,
                 equity: float, cash: float) -> float:
        """Slippage in price units for one fill at ``price`` on fill bar ``bar``."""
        held = 0 if is_entry else self._bars_held(state, si, j, bar)
        shares = 0.0 if is_entry else self._signed_shares(state, si, j)
        try:
            ctx = self._ctx(state, si, bar, j, fill_price=price, bars_held=held, shares=shares,
                            equity=equity, cash=cash)
            value = self._call("on_slippage", "evaluate_slippage",
                               (bar, j, float(price), held, self.arrays[j]), ctx)
            return float(self._number(value, "on_slippage/evaluate_slippage", 0.0))
        except Exception:
            if self.strict:
                raise
            return 0.0

    def entry_signal(self, state: Any, si: int, bar: int, j: int, *, equity: float,
                     cash: float) -> bool:
        try:
            ctx = self._ctx(state, si, bar, j, fill_price=0.0, bars_held=0, shares=0.0,
                            equity=equity, cash=cash)
            return bool(self.on_entry(ctx))
        except Exception:
            if self.strict:
                raise
            return False


def _build_symbol_arrays(cache: SharedDataCache, j: int) -> Dict[str, np.ndarray]:
    """Per-symbol 1-D views (``arrays`` of the Python hooks)."""
    arrs: Dict[str, np.ndarray] = {
        "O": cache.O[:, j],
        "H": cache.H[:, j],
        "L": cache.L[:, j],
        "C": cache.C[:, j],
        "V": cache.V[:, j],
    }
    for name, mat in (cache.extra_matrices or {}).items():
        try:
            arrs[name] = mat[:, j]
        except (TypeError, IndexError):
            continue
    arrs["_dates"] = cache.all_dates
    return arrs


# ---------------------------------------------------------------------------
# Placeholders and the engine run
# ---------------------------------------------------------------------------

_PLACEHOLDER_FIELDS = (
    "max_setups", "qty_price", "qty_round", "price_round",
    "allow_missing_bar", "allow_no_volume",
)


def _order_placeholder(
    index: int,
    protocol: Any,
    cache: SharedDataCache,
    eligibility: np.ndarray | None,
    reserved: Dict[str, np.ndarray],
    hooks: PythonOrderHooks,
):
    """One AdvancedStrategy whose formulas name the strategy's compiled matrices."""
    from photontest.advanced_strategy import AdvancedStrategy

    D, N = cache.C.shape
    prefix = f"pyorder{index}_"

    def column(suffix: str, matrix: np.ndarray, dtype) -> str:
        values = np.asarray(matrix, dtype=dtype)
        if values.shape != (D, N):
            raise PythonStrategyContractError(
                f"Python strategy '{protocol.name}' {suffix} matrix has shape {values.shape}, "
                f"expected {(D, N)}"
            )
        reserved[prefix + suffix] = values
        return prefix + suffix

    if hooks.on_entry is not None:
        entries = np.zeros((D, N), dtype=bool)
    else:
        entries = np.asarray(protocol.compile_entries(cache), dtype=bool)
    if eligibility is not None:
        entries = entries & eligibility
    fields: Dict[str, Any] = {
        "entry_setup": column("entry", entries, bool),
        # The exit decision is the hook's; the column only keeps the rule-exit path live.
        "exit_rule": column("exit", np.zeros((D, N), dtype=bool), bool),
        "setup_score": column("score", protocol.compile_scores(cache), np.float64),
    }
    limits = protocol.compile_entry_limits(cache)
    stops = protocol.compile_entry_stops(cache)
    if limits is not None:
        fields["entry_limit"] = column("entry_limit", limits, np.float64)
    if stops is not None:
        stops = np.asarray(stops, dtype=np.float64)
        if limits is not None:
            # A cell with both prices places the limit order (the Python contract), not a stop-limit.
            stops = np.where(np.isfinite(reserved[prefix + "entry_limit"]), np.nan, stops)
        fields["entry_stop"] = column("entry_stop", stops, np.float64)
    if hooks.has_exit_stop:
        fields["exit_stop"] = column("exit_stop", np.full((D, N), np.nan), np.float64)
    if hooks.has_exit_limit:
        fields["exit_limit"] = column("exit_limit", np.full((D, N), np.nan), np.float64)
    for name in _PLACEHOLDER_FIELDS:
        value = getattr(protocol, name, None)
        if value is not None:
            fields[name] = value
    managed = getattr(protocol, "symbols", None)
    return AdvancedStrategy(
        name=str(protocol.name),
        side=str(protocol.side),
        max_positions=int(protocol.max_positions),
        qty_type=str(protocol.qty_type),
        quantity=float(protocol.quantity),
        symbols=list(managed) if managed is not None else None,
        **fields,
    )


def _target_placeholder(protocol: Any):
    from photontest.advanced_strategy import AdvancedStrategy

    managed = getattr(protocol, "symbols", None)
    return AdvancedStrategy(
        name=str(getattr(protocol, "name", None) or type(protocol).strategy_id),
        side="long",
        position_mode="target",
        entry_setup="",
        exit_rule="",
        quantity_expr="0",
        qty_type=str(getattr(protocol, "qty_type", "weight")),
        quantity=1.0,
        entry_time=str(getattr(protocol, "entry_time", "next_open")),
        exit_time=str(getattr(protocol, "exit_time", "next_open")),
        symbols=list(managed) if managed is not None else None,
        allocation=float(getattr(protocol, "allocation", 0.0) or 0.0),
        strategy_score=float(getattr(protocol, "strategy_score", 0.0) or 0.0),
        max_per_turn=getattr(protocol, "max_per_turn", None),
    )


def _run_python_portfolio(
    protocols: List[Any],
    cache: SharedDataCache,
    initial_capital: float,
    options: Dict[str, Any],
    *,
    target_mode: bool,
    entry_eligibility: List[np.ndarray | None],
) -> list[dict[str, Any]]:
    """Run Python strategies through the canonical compiled engine."""
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    from photontest.engine.results import build_results

    engine_options = {
        key: value
        for key, value in options.items()
        if key not in _PROTOCOL_ONLY_KEYS and not key.startswith("_python_")
    }
    runtime_options = validate_photon_options(engine_options)
    point_value = resolve_backtest_point_value(
        engine_options, options.get("instrument_metadata_by_symbol"), cache.symbols
    )
    if isinstance(point_value, np.ndarray):
        # Heterogeneous imported multipliers: the driver reads them per symbol (as run.py).
        runtime_options.pop("point_value", None)
        runtime_options.pop("PointValue", None)
    matrices = cache.arrays()
    matrices.update(dict(cache.extra_matrices or {}))
    matrices.setdefault("is_in_universe", np.isfinite(cache.C))

    if target_mode:
        placeholders = [_target_placeholder(protocol) for protocol in protocols]
        strategy_objs: list[Any] = list(protocols)
    else:
        point_values = np.broadcast_to(
            np.asarray(point_value, dtype=np.float64), (len(cache.symbols),)
        ).copy()
        strict = bool(options.get("strict_protocol_errors", True))
        reserved: Dict[str, np.ndarray] = {}
        placeholders = []
        strategy_objs = []
        for index, protocol in enumerate(protocols):
            hooks = PythonOrderHooks(protocol, cache=cache, point_values=point_values, strict=strict)
            hooks.eligibility = entry_eligibility[index]
            placeholders.append(_order_placeholder(
                index, protocol, cache, entry_eligibility[index], reserved, hooks,
            ))
            strategy_objs.append(hooks)
        clash = sorted(set(reserved) & set(matrices))
        if clash:
            raise PythonStrategyContractError(
                f"data columns use names reserved for Python strategies: {', '.join(clash)}"
            )
        matrices.update(reserved)

    portfolio = compile_portfolio(
        placeholders,
        matrices,
        runtime_options,
        float(initial_capital),
        dates=cache.all_dates,
        symbols=cache.symbols,
    )
    # The driver discovers the Python hooks on these objects; every execution and
    # accounting object stays compiled and canonical.
    portfolio.strategy_objs = strategy_objs
    portfolio.bar_dates = list(pd.to_datetime(cache.all_dates))
    portfolio.symbols = list(cache.symbols)
    portfolio.matrix_metadata = dict(cache.build_metadata or {})
    state = run_simulation(
        portfolio,
        selector_mode=str(runtime_options.get("selector_mode", "sequential")),
        options=runtime_options,
    )
    return build_results(
        state,
        portfolio,
        include_orders=bool(runtime_options.get("include_orders", False)),
        include_allocator_debug=bool(runtime_options.get("include_allocator_debug", False)),
    )


# ---------------------------------------------------------------------------
# Temporal metadata, indicators and preflight
# ---------------------------------------------------------------------------


def _protocol_temporal_metadata(
    cache: SharedDataCache, options: Dict[str, Any]
) -> dict[str, Any]:
    dates = pd.DatetimeIndex(cache.all_dates)
    detected_intraday = bool(len(dates) and len(dates.normalize().unique()) < len(dates))
    timeframe = str(options.get("timeframe", "1h" if detected_intraday else "1d"))
    market = str(options.get("market", "equity"))
    config = make_timeframe_config(
        timeframe=timeframe,
        market=market,
        bars_per_session=options.get("bars_per_session"),
        trading_days_per_year=int(options.get("trading_days_per_year", 252)),
        strict=bool(options.get("strict_exceptions", False)),
    )
    session_labels: list[int] | None = None
    session_policy: dict[str, str] | None = None
    if config.is_intraday:
        boundary = str(options.get("session_boundary_time", "00:00") or "00:00")
        session_labels = [
            int(value)
            for value in compute_session_ids(dates, session_boundary_time=boundary)
        ]
        session_policy = {
            "kind": "calendar_day" if boundary == "00:00" else "economic_session",
            "market": market,
            "timezone": str(dates.tz) if dates.tz is not None else "naive",
            "boundary_time": boundary,
        }
    use_previous = bool(options.get("use_prev_bar_for_entries", True))
    temporal_contract = build_temporal_contract(
        timeframe=config.timeframe,
        is_intraday=config.is_intraday,
        bars_per_session=config.bars_per_session,
        trading_days_per_year=config.trading_days_per_year,
        bar_count=len(dates),
        session_labels=session_labels,
        session_policy=session_policy,
        bar_offset_minutes=options.get("bar_offset_minutes"),
        bar_label=str(options.get("bar_label", "close")),
        signal_timing="previous_completed_bar" if use_previous else "current_bar",
        decision_timing="previous_completed_bar" if use_previous else "current_bar",
        order_timing=str(options.get("order_timing", "candidate_bar")),
        fill_timing=str(
            options.get("fill_timing", "next_bar_open_or_intrabar_order_touch")
        ),
    )
    payload: dict[str, Any] = {
        "timeframe": config.timeframe,
        "trading_days_per_year": config.trading_days_per_year,
        "bars_per_session": config.bars_per_session,
        "is_intraday": config.is_intraday,
        "temporal_contract": temporal_contract,
    }
    if session_labels is not None and session_policy is not None:
        payload["session_labels"] = session_labels
        payload["session_policy"] = session_policy
    return payload


def _ensure_indicators(
    protocols: List[StrategyProtocol],
    cache: SharedDataCache,
    opts: Dict[str, Any],
) -> None:
    """Compute shared indicators for Python strategies."""
    from photontest.engine.indicator_registry import indicator_name_to_request
    from photontest.engine.library import merge_indicator_requests
    from photontest.indicators_v2 import IndicatorCacheV2
    existing = set(cache.extra_matrices.keys()) if cache.extra_matrices else set()
    # Collect indicator requests from Python strategies
    py_indicators: set[str] = set()
    for p in protocols:
        if isinstance(p, PythonStrategy):
            reqs = p.indicator_requests()
            if reqs:
                py_indicators.update(reqs)
    py_missing = py_indicators - existing
    if not py_missing:
        return

    def _py_indicator_requests(names: set[str]) -> dict:
        req: dict = {}
        unknown: list[str] = []
        unsupported: list[str] = []
        for name in names:
            low = str(name).lower()
            if low.endswith("_avail"):
                base_name = low.removesuffix("_avail")
                single = indicator_name_to_request(base_name)
                if single is None:
                    unknown.append(name)
                    continue
                if low.startswith(("ma_", "ma_volume_", "ma_dollar_")):
                    avail_single: dict[str, Any] = {}
                    for key, value in single.items():
                        if key in {"ma", "ma_volume", "ma_dollar"}:
                            avail_single[f"{key}_avail"] = value
                        else:
                            unsupported.append(name)
                            avail_single = {}
                            break
                    if avail_single:
                        req = merge_indicator_requests(req, avail_single)
                else:
                    unsupported.append(name)
                continue

            single = indicator_name_to_request(low)
            if single is None:
                unknown.append(name)
                continue
            req = merge_indicator_requests(req, single)
        if unknown:
            raise ValueError(
                f"Unknown indicator(s) requested by Python strategy: {', '.join(sorted(unknown))}. "
                f"Use '{{family}}_{{period}}' names (e.g. 'ma_20', 'rsi_14', 'atr_14')."
            )
        if unsupported:
            raise ValueError(
                f"Unsupported indicator(s) requested by Python strategy: {', '.join(sorted(unsupported))}."
            )
        return req

    all_requests = _py_indicator_requests(py_missing)
    if not any(v for v in all_requests.values()):
        return
    built = IndicatorCacheV2.from_cache(cache, all_requests).matrices
    if cache.extra_matrices is None:
        cache.extra_matrices = {}
    for name, matrix in built.items():  # only the requested families, never over a data column (L2)
        cache.extra_matrices.setdefault(name, matrix)


def _canonical_timeframe(value: object) -> str:
    raw = str(value or "1d").strip().lower()
    aliases = {"60m": "1h", "60min": "1h", "1hr": "1h", "day": "1d", "daily": "1d"}
    return aliases.get(raw, raw)


def _preflight_python_execution(
    protocols: List[StrategyProtocol],
    cache: SharedDataCache,
    temporal: Dict[str, Any],
    options: Dict[str, Any],
) -> tuple[list[dict[str, Any]], list[np.ndarray | None]]:
    """Validate Python contracts once and build per-bar/symbol entry eligibility."""
    
    D, N = cache.C.shape
    timeframe = _canonical_timeframe(temporal.get("timeframe", options.get("timeframe", "1d")))
    base = {name: getattr(cache, name, None) for name in ("O", "H", "L", "C", "V")}
    extras = dict(cache.extra_matrices or {})
    evidence: list[dict[str, Any]] = []
    eligibility: list[np.ndarray | None] = []

    for protocol in protocols:
        if not isinstance(protocol, PythonStrategy):
            eligibility.append(None)
            continue
        contract = type(protocol).execution_contract()
        # An instance may derive its warmup from its parameters.
        warmup_bars = int(protocol.warmup_bars)
        if warmup_bars < 0:
            raise PythonStrategyContractError("warmup_bars must be >= 0")
        supported = {_canonical_timeframe(value) for value in contract.supported_timeframes}
        if timeframe not in supported:
            raise PythonStrategyContractError(
                f"Python strategy '{contract.strategy_id}' does not support timeframe "
                f"'{timeframe}' (supported: {', '.join(sorted(supported))})"
            )
        matrices: list[np.ndarray] = []
        missing: list[str] = []
        for field in contract.required_fields:
            matrix = base.get(field)
            if matrix is None:
                matrix = extras.get(field)
            if matrix is None:
                missing.append(field)
                continue
            array = np.asarray(matrix)
            if array.shape != (D, N):
                raise PythonStrategyContractError(
                    f"Python strategy '{contract.strategy_id}' required field '{field}' "
                    f"has shape {array.shape}, expected {(D, N)}"
                )
            matrices.append(array)
        if missing:
            raise PythonStrategyContractError(
                f"Python strategy '{contract.strategy_id}' is missing required field(s): "
                + ", ".join(sorted(missing))
            )

        valid = np.ones((D, N), dtype=bool)
        for matrix in matrices:
            try:
                valid &= np.isfinite(matrix.astype(float, copy=False))
            except (TypeError, ValueError) as exc:
                raise PythonStrategyContractError(
                    f"Python strategy '{contract.strategy_id}' required fields must be numeric"
                ) from exc
        if contract.warmup_scope == "global":
            eligible = valid.copy()
            eligible[: min(D, warmup_bars), :] = False
        else:
            eligible = np.cumsum(valid.astype(np.int64), axis=0) > warmup_bars
            eligible &= valid
        eligibility.append(eligible)
        status = "ready" if bool(eligible.any()) else "insufficient_warmup"
        item = contract.to_dict()
        item.update(
            {
                "warmup_bars": warmup_bars,
                "optional_indicators": list(protocol.indicator_requests()),
                "resolved_timeframe": timeframe,
                "resolved_callback_error_mode": (
                    "fail_run"
                    if bool(options.get("strict_protocol_errors", True))
                    else "diagnostic_continue"
                ),
                "worker_boundary": str(
                    options.get("python_worker_boundary", "in_process")
                ),
                "worker_timeout_seconds": float(
                    options.get("python_worker_timeout_seconds", 300.0)
                ),
                "status": status,
                "eligible_symbol_bars": int(eligible.sum()),
            }
        )
        evidence.append(item)
    return evidence, eligibility


# ---------------------------------------------------------------------------
# Worker boundary
# ---------------------------------------------------------------------------


def _isolated_protocol_worker(
    connection,
    protocols: List[StrategyProtocol],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float,
    options: Dict[str, Any],
    single: bool,
) -> None:
    """Execute one Python-bearing run in a killable child process."""
    try:
        child_options = dict(options)
        child_options["_python_worker_active"] = True
        result = _run_python_path(
            protocols, df_or_cache, initial_capital, child_options, single
        )
        connection.send({"status": "ok", "result": result})
    except BaseException as exc:  # process boundary must report every terminal failure
        connection.send(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        connection.close()


def _terminate_python_worker(process: mp.Process) -> None:
    if process.is_alive():
        process.terminate()
        process.join(timeout=2.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=2.0)


def _run_protocol_isolated(
    protocols: List[StrategyProtocol],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float,
    options: Dict[str, Any],
    single: bool,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    try:
        timeout_seconds = float(options.get("python_worker_timeout_seconds", 300.0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise PythonStrategyContractError(
            "python_worker_timeout_seconds must be finite and positive"
        ) from exc
    if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise PythonStrategyContractError(
            "python_worker_timeout_seconds must be finite and positive"
        )
    cancellation = options.get("python_cancel_event")
    child_options = {
        key: value
        for key, value in options.items()
        if key != "python_cancel_event"
    }
    context = mp.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_isolated_protocol_worker,
        args=(
            child_connection,
            protocols,
            df_or_cache,
            initial_capital,
            child_options,
            single,
        ),
        name="photontest-python-strategy-worker",
    )
    try:
        process.start()
    except Exception as exc:
        parent_connection.close()
        child_connection.close()
        raise PythonStrategyWorkerError(
            "Python strategy could not enter the isolated worker boundary; "
            "strategies must be importable/serializable"
        ) from exc
    child_connection.close()
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            if cancellation is not None and bool(cancellation.is_set()):
                _terminate_python_worker(process)
                raise PythonStrategyCancelledError(
                    "Python strategy run was cancelled; worker was terminated"
                )
            if parent_connection.poll(0.02):
                payload = parent_connection.recv()
                process.join(timeout=2.0)
                if payload.get("status") == "ok":
                    return payload["result"]
                raise PythonStrategyWorkerError(
                    f"Python strategy worker failed ({payload.get('error_type', 'Error')}): "
                    f"{payload.get('message', '')}\n{payload.get('traceback', '')}"
                )
            if time.monotonic() >= deadline:
                _terminate_python_worker(process)
                raise PythonStrategyTimeoutError(
                    f"Python strategy worker exceeded {timeout_seconds:g} seconds and was terminated"
                )
            if not process.is_alive():
                process.join(timeout=2.0)
                raise PythonStrategyWorkerError(
                    f"Python strategy worker exited with code {process.exitcode} without a result"
                )
    finally:
        parent_connection.close()
        _terminate_python_worker(process)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def run_backtest_protocol(
    strategies: Union[StrategyProtocol, Sequence[StrategyProtocol]],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float = 100000.0,
    options: Dict[str, Any] | None = None,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Run ``StrategyProtocol`` strategies (Python or DSL-wrapped) on the main engine.

    All-DSL portfolios run through ``run_backtest_advanced_fast``. Python portfolios
    (all order mode or all target mode) run through the compiled engine with their hooks.
    Mixed DSL/Python portfolios are refused. A single strategy returns one result dict; a
    sequence returns a list (a multi-strategy portfolio adds its PORTFOLIO row).
    """
    opts = options or {}

    if not isinstance(strategies, Sequence):
        protocol_list: List[StrategyProtocol] = [strategies]
        single = True
    else:
        protocol_list = list(strategies)
        single = False

    if all(isinstance(p, DSLStrategyAdapter) for p in protocol_list):
        return _delegate_to_engine_dispatch(protocol_list, df_or_cache, initial_capital, opts, single)

    if any(isinstance(p, DSLStrategyAdapter) for p in protocol_list):
        raise PythonStrategyContractError(
            "Mixed DSL and Python portfolios are unavailable. Run the DSL portfolio "
            "through the engine directly or use an all-Python portfolio."
        )

    if dispatch._core(opts) == "rust_only":
        raise dispatch.RustFallbackRefused(f"core='rust_only': {dispatch.PYTHON_STRATEGY}")
    for key, name in (("currency", "Currency"), ("idle_cash", "IdleCash"), ("shrink_to_fit", "ShrinkToFit")):
        if opts.get(key) not in (None, ""):
            raise ValueError(f"{name} ({key}) runs on the Rust core only, and a Python strategy runs on the Python engine: "
                             "leave it out")
    if unkept := unkept_group_limits(protocol_list, opts):
        raise ValueError("; ".join(unkept))

    boundary = str(
        opts.get("python_worker_boundary")
        or getattr(df_or_cache, "python_worker_boundary", None)
        or getattr(df_or_cache, "attrs", {}).get("python_worker_boundary")
        or "in_process"
    )
    if boundary not in {"isolated_process", "in_process", "diagnostic_in_process"}:
        raise PythonStrategyContractError(
            "python_worker_boundary must be isolated_process, in_process or diagnostic_in_process"
        )
    if boundary == "isolated_process" and not bool(opts.get("_python_worker_active")):
        return _run_protocol_isolated(
            protocol_list, df_or_cache, initial_capital, opts, single
        )

    runtime_options = dict(opts)
    runtime_options["python_worker_boundary"] = boundary
    return _run_python_path(
        protocol_list, df_or_cache, initial_capital, runtime_options, single
    )


def _delegate_to_engine_dispatch(
    protocols: List[StrategyProtocol],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float,
    opts: Dict[str, Any],
    single: bool,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Unwrap DSL adapters and run them on the engine."""
    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    strats = [p._strat for p in protocols]
    return run_backtest_advanced_fast(
        strats if not single else strats[0],
        df_or_cache,
        initial_capital=initial_capital,
        options=opts,
    )


def _run_python_path(
    protocols: List[StrategyProtocol],
    df_or_cache: Union[pd.DataFrame, SharedDataCache],
    initial_capital: float,
    opts: Dict[str, Any],
    single: bool,
) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
    """Validate the Python run and execute it on the engine."""
    dtype = opts.get("dtype", "float32")
    data_attrs = dict(getattr(df_or_cache, "attrs", {}) or {})
    if isinstance(df_or_cache, SharedDataCache):
        for field in ("account_model", "instrument_metadata_by_symbol"):
            value = getattr(df_or_cache, field, None)
            if value is not None:
                data_attrs[field] = value

    if isinstance(df_or_cache, SharedDataCache):
        # Run-local: indicators requested by the strategies never enter the caller's cache.
        cache = copy.copy(df_or_cache)
        cache.extra_matrices = dict(df_or_cache.extra_matrices or {})
    else:
        cache = SharedDataCache.from_df(
            df_or_cache,
            dtype=dtype,
            **resolve_cache_build_options(opts),
        )
    raw_account_model = str(
        opts.get("account_model") or data_attrs.get("account_model") or ""
    ).strip()
    if not raw_account_model:
        raise AccountModelError("Direct protocol execution requires an explicit account_model")
    raw_metadata = opts.get("instrument_metadata_by_symbol") or data_attrs.get(
        "instrument_metadata_by_symbol"
    )
    if not isinstance(raw_metadata, dict) or not raw_metadata:
        raise AccountModelError(
            "Direct protocol execution requires non-empty instrument_metadata_by_symbol"
        )
    market = str(opts.get("market", "equity") or "equity").strip().lower()
    asset_class = {
        "crypto": "crypto_spot",
        "spot": "crypto_spot",
        "future": "futures",
    }.get(market, market)
    requested_leverage = (
        opts.get("max_leverage", 1.0)
        if bool(opts.get("enable_leverage", False))
        else 1.0
    )
    resolve_account_capabilities(
        AccountCapabilityRequest(
            model_id=raw_account_model,
            asset_class=asset_class,
            instrument_metadata=raw_metadata,
            required_symbols=tuple(str(symbol) for symbol in cache.symbols),
            declared_sides=tuple(
                str(protocol.side)
                for protocol in protocols
                if not bool(getattr(protocol, "is_tracker", False))
            ),
            requested_leverage=requested_leverage,
        )
    )
    refuse_point_value_conflict(opts, raw_metadata)  # this path resolves before any validation
    point_value = resolve_backtest_point_value(opts, raw_metadata, cache.symbols)
    resolved_metadata_identity = instrument_metadata_identity(raw_metadata)
    declared_metadata_identity = opts.get("instrument_metadata_identity")
    if (
        declared_metadata_identity is not None
        and str(declared_metadata_identity) != resolved_metadata_identity
    ):
        raise AccountModelError(
            "instrument_metadata_identity does not match realized instrument metadata"
        )
    from photontest.reconciliation_manifest import (
        build_matrix_data_identity,
        build_run_input_manifest,
        declared_semantic_fields,
        derive_run_data_contract,
    )

    input_temporal = _protocol_temporal_metadata(cache, opts)
    from photontest.engine.strategy_clock import normalize_decision_timeframe
    if opts.get("data_definitions") or opts.get("tf_data"):
        raise PythonStrategyContractError(
            "Python protocol execution does not support backtest Data clocks or supplied timeframe sources"
        )
    for protocol in protocols:
        requested = getattr(protocol, "decision_timeframe", None)
        if requested is not None and normalize_decision_timeframe(requested) != _canonical_timeframe(input_temporal["timeframe"]):
            raise PythonStrategyContractError("Python protocol execution does not support mixed strategy clocks")
        if getattr(protocol, "session", None) or getattr(protocol, "daily_setup", None) not in (None, ""):
            raise PythonStrategyContractError("Python protocol execution does not support named-session clocks or DailySetup")
        if any(str(getattr(protocol, field, "")).strip().lower() == "day" for field in
               ("entry_order_tif", "exit_stop_tif", "exit_limit_tif")):
            raise PythonStrategyContractError("Python protocol execution does not support backtest Day order duration")
    input_identity = build_matrix_data_identity(
        matrices=cache.arrays(),
        dates=cache.all_dates,
        symbols=cache.symbols,
        provider=str(opts.get("input_provider", "in_memory")),
        provider_version=(
            str(opts["input_provider_version"])
            if opts.get("input_provider_version") is not None
            else None
        ),
        query={
            "analysis_start": opts.get("analysis_start"),
            "analysis_end": opts.get("analysis_end"),
            "timeframe": input_temporal["timeframe"],
            "market": opts.get("market", "equity"),
            "session": opts.get("session", "rth"),
        },
        symbol_mapping=opts.get("symbol_mapping"),
    )
    input_manifest = build_run_input_manifest(
        manifest_id=str(opts.get("run_id", "direct-protocol-run")),
        engine="protocol",
        requested_start_date=str(opts.get("analysis_start") or cache.all_dates[0]),
        requested_end_date=str(opts.get("analysis_end") or cache.all_dates[-1]),
        loaded_data_identity=input_identity,
        data_contract=derive_run_data_contract(
            options=opts,
            instrument_metadata_by_symbol=raw_metadata,
            instrument_metadata_identity=resolved_metadata_identity,
        ),
        timezone=str(opts.get("timezone", "America/New_York")),
        calendar=str(opts.get("calendar", "XNYS")),
        session=str(opts.get("session", "rth")),
        timeframe=str(input_temporal["timeframe"]),
        bar_offset_minutes=opts.get("bar_offset_minutes"),
        # `timeframe` comes from the loaded frame's temporal contract, so it is a fact
        # about the data rather than a default standing in for one.
        declared_semantic_fields=declared_semantic_fields(opts),
        # Only a loader fact when the caller did not name it.
        loader_fact_fields=(
            () if "timeframe" in declared_semantic_fields(opts) else ("timeframe",)
        ),
        bar_label=str(opts.get("bar_label", "close")),
        adjustment_policy=str(opts.get("adjustment_policy", "unspecified")),
        missing_data_policy=str(opts.get("missing_data_policy", "explicit_nan_grid")),
        snapshot_policy=str(opts.get("snapshot_policy", "finalized_close")),
        rank_tie_policy=str(opts.get("rank_tie_policy", "stable_symbol_ascending")),
        date_slice_policy=str(
            opts.get("date_slice_policy", "inclusive_start_inclusive_end")
        ),
        lookback_warmup_policy=str(
            opts.get("lookback_warmup_policy", "full_required_history_or_refuse")
        ),
        continuous_futures_policy=str(
            opts.get("continuous_futures_policy", "not_applicable")
        ),
        account_model=raw_account_model,
        instrument_metadata_identity=resolved_metadata_identity,
    )

    _ensure_indicators(protocols, cache, opts)

    python_execution, entry_eligibility = _preflight_python_execution(
        protocols, cache, input_temporal, opts
    )
    runtime_opts = dict(opts)
    if not isinstance(point_value, np.ndarray):
        runtime_opts["point_value"] = point_value
    runtime_opts["account_model"] = raw_account_model
    runtime_opts["instrument_metadata_by_symbol"] = raw_metadata

    modes = {
        str(getattr(protocol, "position_mode", "orders")).strip().lower()
        for protocol in protocols
    }
    if "target" in modes and len(modes) > 1:
        raise PythonStrategyContractError(
            "Python target and order strategies cannot share one portfolio run"
        )
    results = _run_python_portfolio(
        protocols,
        cache,
        initial_capital,
        runtime_opts,
        target_mode="target" in modes,
        entry_eligibility=entry_eligibility,
    )
    for result in results:
        for key, value in input_temporal.items():
            result.setdefault(key, value)
        result["core_path"] = "python"
        result["warning_events"] = [*(result.get("warning_events") or ()), {
            "stage": "info", "handler": "data_notice", "exception_type": "Info", "message": dispatch.PYTHON_STRATEGY}]
        result["input_manifest"] = dict(input_manifest)
        result["python_execution_contracts"] = python_execution
        result["python_worker_boundary"] = str(
            opts.get("python_worker_boundary", "in_process")
        )
        if python_execution and all(
            item["status"] == "insufficient_warmup" for item in python_execution
        ):
            result["execution_status"] = "insufficient_warmup"
        elif (
            not bool(opts.get("strict_protocol_errors", True))
            or opts.get("python_worker_boundary") == "diagnostic_in_process"
        ):
            result["execution_status"] = "degraded_diagnostic"
    if single:
        return results[0]
    # A one-item sequence returns a one-item list; a portfolio keeps its PORTFOLIO row.
    return results if len(protocols) > 1 else results[:1]

