"""Pure runtime-state aggregations extracted from the Photon driver.

The functions here deliberately avoid mutating ``SimulationState``. They are
small enough to unit-test directly while preserving the driver's existing
runtime-variable semantics.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

from photontest.engine.core.numerics import advance_realtest_statistics

(RT_TWEQ, RT_NETPCT, RT_PROFIT, RT_PEAK_PROFIT, RT_PEAK_TWEQ, RT_DDPCT,
 RT_DDDLR, RT_DDBARS, RT_MAXDDPCT, RT_MAXDDDLR, RT_MAXDDBARS) = range(11)
RT_STAT_SLOTS = {'RTTWEQ': RT_TWEQ, 'RTNetPct': RT_NETPCT, 'RTDDPct': RT_DDPCT,
                 'RTDDDlr': RT_DDDLR, 'RTDDBars': RT_DDBARS, 'RTMaxDDPct': RT_MAXDDPCT,
                 'RTMaxDDDlr': RT_MAXDDDLR, 'RTMaxDDBars': RT_MAXDDBARS}
# The statistics ring's twelfth value (543 row 21, strategy_numbers.STATISTIC_SERIES): the allocation each row's
# statistics divided by (S.Alloc[k]); S.Equity[k] is the scope's start plus RT_PROFIT.
RT_ALLOC = 11


# Statistics advanced at every closed bar from the marked equity (driver.py, core/kernel.py, rust_core stats.rs), so
# they have the same meaning on intraday bars: a PhotonTest extension (docs/PHOTONTEST_AND_REALTEST.md).
RT_INTRADAY_EQUITY_READS = frozenset({'rttweq', 'rtnetpct', 'rtddpct', 'rtdddlr', 'rtddbars', 'rtmaxddpct',
                                      'rtmaxdddlr', 'rtmaxddbars', 'rtprevnetpct', 'rtprevtweq'})


def initial_realtest_statistics(start_equity: float, account_size: float, compounded: bool = True) -> np.ndarray:
    values = np.zeros(11, dtype=np.float64)
    values[RT_TWEQ] = values[RT_PEAK_TWEQ] = start_equity / account_size if compounded else start_equity
    return values


def realtest_trade_period_values(records, bar: int, first_bar: int | None = None) -> dict[str, float]:
    """A native statistic period includes partial and flat closed trade pieces."""
    values = dict.fromkeys(('RTExits', 'RTWins', 'RTLosses', 'RTWinAmt', 'RTLossAmt',
                           'RTWinPct', 'RTLossPct', 'RTWinPctAlloc', 'RTLossPctAlloc', 'RTRollCosts'), 0.)
    first_bar = bar if first_bar is None else first_bar
    for record in reversed(records):
        if int(record['exit_date']) < first_bar:
            break
        if int(record['exit_date']) > bar:
            continue
        values['RTExits'] += 1.
        values['RTRollCosts'] += float(record.get('roll_costs', 0.0))
        profit = float(record['pnl'])
        if profit == 0:
            continue
        prefix = 'RTWin' if profit > 0 else 'RTLoss'
        values['RTWins' if profit > 0 else 'RTLosses'] += 1.
        amount = abs(profit)
        values[prefix+'Amt'] += amount
        size = abs(float(record['entry_price']) * float(record['shares'])) * float(record.get('point_value', 1.))
        if size > 0:
            values[prefix+'Pct'] += amount / size
        allocation = float(record.get('allocation_basis', 0.))
        if allocation > 0:
            values[prefix+'PctAlloc'] += amount / allocation
    return values


def perpetual_funding_without_rates(opts: Mapping[str, Any], symbols: Iterable[Any]) -> bool:
    """accrue_funding on a perpetual-futures book without a funding_rate matrix: the run is an error (both cores)."""
    metadata = opts.get("instrument_metadata_by_symbol") or {}
    return (
        str(opts.get("asset_class") or opts.get("market") or "").strip().lower() == "crypto_linear_perp"
        or str(opts.get("account_model") or "").strip() == "usdt_crypto_linear_perp"
        or any(
            isinstance(metadata.get(symbol), Mapping)
            and str(metadata[symbol].get("asset_class") or "").strip().lower() == "crypto_linear_perp"
            for symbol in symbols
        )
    )


def compute_strategy_initial_capitals(strategies: list[Any], initial_capital: float) -> list[float]:
    """Allocate real capital once; tracker capital is an independent analytic basis."""
    tracker = [bool(getattr(strategy, "is_tracker", False)) for strategy in strategies]
    allocations = [float(getattr(strategy, "allocation", 0.0) or 0.0) for strategy in strategies]
    if any(value < 0.0 for value in allocations):
        raise ValueError("Strategy allocation cannot be negative")
    real_allocations = [value for value, analytic in zip(allocations, tracker) if not analytic]
    allocation_sum = float(sum(real_allocations))
    if allocation_sum > 1.0 + 1e-9:
        raise ValueError(f"Strategy allocations sum to {allocation_sum} > 1.0")
    default = float(initial_capital / (len(real_allocations) or max(1, len(strategies))))
    real_default = all(value == 0.0 for value in real_allocations)
    return [
        default if (analytic and value == 0.0) or (not analytic and real_default)
        else float(initial_capital * value)
        for value, analytic in zip(allocations, tracker)
    ]


_UNSUPPORTED_TARGET_LOT_IDENTIFIERS = frozenset(
    {"EntryDate", "EntryBar", "EntryTime"}
)


def validate_target_runtime_identifiers(expression: str) -> None:
    """Reject lot-identity fields whose meaning is ambiguous after target adds/trims."""
    identifiers = {name.casefold() for name in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", str(expression))}
    unsupported = sorted(name for name in _UNSUPPORTED_TARGET_LOT_IDENTIFIERS if name.casefold() in identifiers)
    if unsupported:
        names = ", ".join(unsupported)
        raise ValueError(
            f"target-position formulas do not yet define lot identifier(s): {names}"
        )

from photontest.expr_eval import BarContext
from photontest.own_bars import OwnRows
from photontest.realtest_trade_aliases import FORMULA_TRADE_ALIASES, value_for_alias


StrategyRuntimeSnapshotTuple = tuple[float, float, float, float, float, float, int]
RuntimeExpressionBaseData = dict[str, float | bool]


@dataclass(frozen=True, slots=True)
class RuntimeOptionWarning:
    handler: str
    fallback_action: str
    message: str
    exception_type: str
    expression: str
    strategy_index: int | None = None
    symbol_index: int | None = None
    bar_index: int | None = None

    def as_emit_kwargs(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "handler": self.handler,
            "fallback_action": self.fallback_action,
            "message": self.message,
            "exception_type": self.exception_type,
            "expression": self.expression,
        }
        if self.strategy_index is not None:
            payload["strategy_index"] = self.strategy_index
        if self.symbol_index is not None:
            payload["symbol_index"] = self.symbol_index
        if self.bar_index is not None:
            payload["bar_index"] = self.bar_index
        return payload


def _runtime_scalar_at_bar(arr: np.ndarray, bar_index: int) -> float | bool:
    val = arr[int(bar_index)]
    return bool(val.item()) if arr.dtype.kind == "b" else float(val.item())


def runtime_expression_text(obj: Any, attr_name: str) -> str | None:
    """Return a stripped expression attribute for runtime diagnostics."""
    value = getattr(obj, attr_name, None)
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


def format_runtime_warning(payload: Mapping[str, Any]) -> str:
    """Format a runtime-warning payload using the driver's message shape."""
    parts = [
        f"{str(payload.get('stage', 'runtime'))}/{str(payload.get('handler', 'unknown'))}: "
        f"{str(payload.get('exception_type', 'Exception'))}"
    ]
    strategy = payload.get("strategy")
    if strategy:
        parts.append(f"strategy={strategy}")
    symbol = payload.get("symbol")
    if symbol:
        parts.append(f"symbol={symbol}")
    if payload.get("bar") is not None:
        parts.append(f"bar={payload['bar']}")
    expression = payload.get("expression")
    if expression:
        parts.append(f"expression={expression!r}")
    parts.append(f"fallback={str(payload.get('fallback_action', 'continued'))}")
    message = str(payload.get("message", "")).strip()
    if message:
        parts.append(f"message={message}")
    return " | ".join(parts)


DATA_ENDED_SESSIONS = 5  # 1d: sessions without a bar after which a held symbol's position closes (data_ended)


def stale_close_table(observed: np.ndarray, sessions: np.ndarray | None) -> np.ndarray:
    """1d: (2, k) int64 (row, symbol), by row: where a held position on a symbol that has had no bar for
    DATA_ENDED_SESSIONS consecutive sessions (after its first bar) closes with ``data_ended``.

    Causal: each row depends only on rows up to it. ``observed`` (D, N) is whether the symbol has a bar on a row.
    ``sessions`` None: every row is a session, complete at its own close (daily and longer bars), so the close is
    on the 5th row without a bar. Otherwise each row's session id (intraday): a session is known complete when a
    later session starts, so the close is on the first row of the next session, unless the symbol has a bar on that
    row (it came back: an ordinary gap)."""
    observed = np.asarray(observed, dtype=np.bool_)
    d, n = observed.shape
    if d == 0 or n == 0:
        return np.zeros((2, 0), dtype=np.int64)
    if sessions is None:
        starts = np.arange(d)
        present = observed
    else:
        sid = np.asarray(sessions)
        starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
        present = np.logical_or.reduceat(observed, starts, axis=0)
    idx = np.arange(len(starts), dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(present, idx, np.int32(-1)), axis=0)  # last session with a bar
    run = np.where(last >= 0, idx - last, np.int32(0))  # sessions without a bar since then, this one included
    if sessions is None:
        hit = run == DATA_ENDED_SESSIONS
    else:  # the run of complete sessions before this one, and no bar on this session's first row
        hit = np.zeros_like(present)
        hit[1:] = (run[:-1] == DATA_ENDED_SESSIONS) & ~observed[starts[1:]]
    k, j = np.nonzero(hit)  # by session, then symbol: rows ascending
    return np.vstack([starts[k], j]).astype(np.int64)


def stale_close_from_columnar(
    n_rows: int,
    offsets: np.ndarray,
    rows: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    sessions: np.ndarray | None,
    *,
    skip_symbols: set[int] | None = None,
    extra_observed: dict[int, set[int]] | None = None,
) -> list[tuple[int, int]]:
    """Sparse equivalent of ``stale_close_table`` over columnar slices without allocating a dense (D, N) matrix."""
    n_syms = len(offsets) - 1
    if n_rows == 0 or n_syms == 0:
        return []
    skip = skip_symbols or set()
    # Map symbol -> sorted extra observed grid rows (live feed misses).
    extra_by_sym: dict[int, list[int]] = {}
    if extra_observed:
        for row_idx, cols in extra_observed.items():
            for j in cols:
                extra_by_sym.setdefault(int(j), []).append(int(row_idx))
        for lst in extra_by_sym.values():
            lst.sort()

    hits: list[tuple[int, int]] = []
    if sessions is None:
        for j in range(n_syms):
            if j in skip:
                continue
            a, b = int(offsets[j]), int(offsets[j + 1])
            obs_rows: np.ndarray
            if b > a:
                life = (~np.isnan(o[a:b])) | (~np.isnan(h[a:b])) | (~np.isnan(l[a:b])) | (~np.isnan(c[a:b]))
                if life.all():
                    obs_rows = np.asarray(rows[a:b], dtype=np.int64)
                else:
                    obs_rows = np.asarray(rows[a:b], dtype=np.int64)[life]
            else:
                obs_rows = np.empty(0, dtype=np.int64)
            extra = extra_by_sym.get(j)
            if extra:
                obs_rows = np.union1d(obs_rows, np.asarray(extra, dtype=np.int64))
            if obs_rows.size == 0:
                continue
            # Internal gaps: gap >= DATA_ENDED_SESSIONS + 1 means obs_rows[i] + DATA_ENDED_SESSIONS is a hit
            if obs_rows.size > 1:
                gaps = np.diff(obs_rows)
                gap_idx = np.flatnonzero(gaps > DATA_ENDED_SESSIONS)
                for idx in gap_idx:
                    hits.append((int(obs_rows[idx]) + DATA_ENDED_SESSIONS, j))
            # Tail after last observed bar
            tail_hit = int(obs_rows[-1]) + DATA_ENDED_SESSIONS
            if tail_hit < n_rows:
                hits.append((tail_hit, j))
    else:
        sid = np.asarray(sessions)
        starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
        n_sess = len(starts)
        if n_sess <= DATA_ENDED_SESSIONS:
            return []
        sess_of_row = np.searchsorted(starts, np.arange(n_rows, dtype=np.int64), side="right") - 1
        start_set_mask = np.zeros(n_rows, dtype=np.bool_)
        start_set_mask[starts] = True
        for j in range(n_syms):
            if j in skip:
                continue
            a, b = int(offsets[j]), int(offsets[j + 1])
            if b > a:
                life = (~np.isnan(o[a:b])) | (~np.isnan(h[a:b])) | (~np.isnan(l[a:b])) | (~np.isnan(c[a:b]))
                if life.all():
                    obs_rows = np.asarray(rows[a:b], dtype=np.int64)
                else:
                    obs_rows = np.asarray(rows[a:b], dtype=np.int64)[life]
            else:
                obs_rows = np.empty(0, dtype=np.int64)
            extra = extra_by_sym.get(j)
            if extra:
                obs_rows = np.union1d(obs_rows, np.asarray(extra, dtype=np.int64))
            if obs_rows.size == 0:
                continue
            obs_sess = np.unique(sess_of_row[obs_rows])
            # A hit at session s (s >= 1) occurs iff run[s-1] == DATA_ENDED_SESSIONS and not observed[starts[s]].
            # That means s - 1 - prev_obs_sess == DATA_ENDED_SESSIONS => s == prev_obs_sess + DATA_ENDED_SESSIONS + 1,
            # with no observed bar in sessions (prev_obs_sess, s - 1], and no bar on starts[s].
            # Note: if obs_sess has an element == s, we must still check whether starts[s] itself was observed!
            step = DATA_ENDED_SESSIONS + 1
            if obs_sess.size > 1:
                gaps = np.diff(obs_sess)
                for idx in np.flatnonzero(gaps >= step):
                    cand_s = int(obs_sess[idx]) + step
                    start_row = int(starts[cand_s])
                    # Check if symbol has a bar on start_row (only possible when gaps[idx] == step)
                    if gaps[idx] == step:
                        pos = int(np.searchsorted(obs_rows, start_row))
                        if pos < obs_rows.size and obs_rows[pos] == start_row:
                            continue
                    hits.append((start_row, j))
            tail_s = int(obs_sess[-1]) + step
            if tail_s < n_sess:
                hits.append((int(starts[tail_s]), j))
    hits.sort()
    return hits


def data_gap_warning(symbol: str, first_row: int, last_row: int, dates: Any) -> dict[str, Any]:
    """G4: a held position over a gap inside a symbol's data (wholly missing bars, no source lifecycle)."""
    first, last = ((dates[int(first_row)], dates[int(last_row)]) if dates is not None
                   else (int(first_row), int(last_row)))
    return {
        "stage": "data", "handler": "symbol_data_gap", "strategy": None, "symbol": symbol,
        "bar": int(first_row), "expression": None, "exception_type": "DataCoverageWarning",
        "fallback_action": "hold_at_last_close",
        "message": (f"{symbol}: no bar from {first} to {last} ({int(last_row) - int(first_row) + 1} rows) while a "
                    "position was held; it is valued at its last close there and no order can fill"),
    }


def after_ending_repeat(payload: Mapping[str, Any], ending_rows: Mapping[str, int],
                        seen: set) -> Mapping[str, Any] | None:
    """Q5/G1: a held position past its symbol's unknown data ending (carried at the last close) still
    evaluates its exit rule, levels and Slippage on every later row, non-finite there; nothing can fill
    on those rows. Report each runtime warning (handler, fallback, expression, strategy, symbol) once
    after the ending: ``None`` for a repeat, else the payload (the first one says that repeats are not
    reported). Distinct warnings of one handler (e.g. a commission formula's two fallbacks) stay apart."""
    symbol, bar = payload.get("symbol"), payload.get("bar")
    last = ending_rows.get(symbol) if symbol is not None else None
    if last is None or bar is None or int(bar) <= int(last) or payload.get("stage") != "runtime":
        return payload
    key = (payload.get("handler"), payload.get("fallback_action"), payload.get("expression"),
           payload.get("strategy"), symbol)
    if key in seen:
        return None
    seen.add(key)
    return {**payload, "message": f"{payload.get('message', '')} (after {symbol}'s data ended at bar {int(last)}; "
                                  "later rows not reported)"}


def resolve_runtime_strategy_cash(
    *,
    shared_cash: bool,
    cash: np.ndarray,
    cash_strat: np.ndarray | None,
    strategy_index: int,
) -> float:
    """Resolve runtime cash visible to one strategy."""
    if bool(shared_cash):
        return float(cash[0])
    assert cash_strat is not None
    return float(cash_strat[int(strategy_index)])


def resolve_runtime_trade_excursion_values(
    *,
    track_excursions: bool,
    trade_mae: np.ndarray | None,
    trade_mfe: np.ndarray | None,
    strategy_index: int,
    symbol_index: int,
) -> tuple[float, float]:
    """Resolve runtime trade MAE/MFE values from optional state arrays."""
    if not bool(track_excursions):
        return 0.0, 0.0
    assert trade_mae is not None and trade_mfe is not None
    return (
        float(trade_mae[int(strategy_index), int(symbol_index)]),
        float(trade_mfe[int(strategy_index), int(symbol_index)]),
    )


@dataclass(frozen=True, slots=True)
class StrategyRuntimeSnapshot:
    strategy_m2m: float
    strategy_mae: float
    strategy_mfe: float
    strategy_equity: float
    strategy_drawdown_pct: float
    strategy_drawdown_dollars: float
    strategy_drawdown_bars: int

    def as_tuple(self) -> StrategyRuntimeSnapshotTuple:
        return (
            float(self.strategy_m2m),
            float(self.strategy_mae),
            float(self.strategy_mfe),
            float(self.strategy_equity),
            float(self.strategy_drawdown_pct),
            float(self.strategy_drawdown_dollars),
            int(self.strategy_drawdown_bars),
        )


@dataclass(slots=True)
class StrategyRuntimeSnapshotMemo:
    """Per-strategy/formula-bar memo for runtime snapshot aggregation."""

    _cache: dict[tuple[int, int], StrategyRuntimeSnapshotTuple] = field(
        default_factory=dict
    )

    def clear(self) -> None:
        self._cache.clear()

    def discard_strategies(self, strategy_mask: np.ndarray) -> None:
        """Drop the cached snapshots of the strategies flagged in ``strategy_mask``."""
        for key in [key for key in self._cache if strategy_mask[key[0]]]:
            del self._cache[key]

    def get_or_compute(
        self,
        strategy_index: int,
        formula_bar: int,
        *,
        current_bar: int,
        n_bars: int,
        compute: Callable[[int, int], StrategyRuntimeSnapshotTuple],
        fallback: Callable[[int], StrategyRuntimeSnapshotTuple],
    ) -> StrategyRuntimeSnapshotTuple:
        key = (int(strategy_index), int(formula_bar))
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        bar_eval = int(formula_bar) if int(formula_bar) >= 0 else int(current_bar)
        if bar_eval < 0 or bar_eval >= int(n_bars):
            result = fallback(int(strategy_index))
        else:
            result = compute(int(strategy_index), bar_eval)
        self._cache[key] = result
        return result


def compute_strategy_runtime_snapshot(
    *,
    active: np.ndarray,
    shares: np.ndarray,
    fill_price_exec: np.ndarray,
    close_px: np.ndarray,
    high_px: np.ndarray,
    low_px: np.ndarray,
    side: int | float | np.ndarray,
    shared_cash: bool,
    strategy_cash: float | None,
    per_strategy_initial_capital: float,
    realized_pnl: float,
    strategy_equity_peak: float,
    strategy_drawdown_bars: int,
    is_tracker: bool = False,
    point_value: float = 1.0,
    evaluation_bar_counted: bool = False,
) -> StrategyRuntimeSnapshot:
    """Aggregate one strategy's live runtime snapshot at a formula bar.

    Existing driver semantics are intentionally preserved:
    non-finite close marks only suppress M2M/position value for that symbol;
    finite high/low still contribute to MAE/MFE. The price sums are scaled by the
    contract point value, so they are in money like realized PnL and cash.
    ``evaluation_bar_counted``: the drawdown-bar counter already includes the formula bar
    (a read of an earlier bar's close), so it is not counted again (SSS-7).
    """
    side_values = np.asarray(side, dtype=np.float64)
    if side_values.ndim == 0:
        side_values = np.full(len(active), float(side_values), dtype=np.float64)
    if side_values.shape != np.asarray(active).shape:
        raise ValueError("strategy runtime side must be scalar or match active symbols")
    mixed_point_values = isinstance(point_value, np.ndarray)
    strategy_m2m = 0.0
    strategy_mae = 0.0
    strategy_mfe = 0.0
    position_value = 0.0

    for symbol_idx in range(int(len(active))):
        if not bool(active[symbol_idx]):
            continue
        side_f = float(side_values[symbol_idx])
        shares_i = float(shares[symbol_idx])
        fill_px = float(fill_price_exec[symbol_idx])
        if shares_i == 0.0 or not np.isfinite(fill_px):
            continue
        pv = float(point_value[symbol_idx]) if mixed_point_values else 1.0
        mark_px = float(close_px[symbol_idx])
        if np.isfinite(mark_px):
            strategy_m2m += float(side_f * shares_i * (mark_px - fill_px) * pv)
            position_value += float(side_f * shares_i * mark_px * pv)
        worst_px = (
            float(low_px[symbol_idx]) if side_f > 0.0 else float(high_px[symbol_idx])
        )
        if np.isfinite(worst_px):
            strategy_mae += float(side_f * shares_i * (worst_px - fill_px) * pv)
        best_px = (
            float(high_px[symbol_idx]) if side_f > 0.0 else float(low_px[symbol_idx])
        )
        if np.isfinite(best_px):
            strategy_mfe += float(side_f * shares_i * (best_px - fill_px) * pv)

    point_value = 1.0 if mixed_point_values else float(point_value)
    strategy_m2m = strategy_m2m * point_value
    strategy_mae = strategy_mae * point_value
    strategy_mfe = strategy_mfe * point_value
    position_value = position_value * point_value
    if shared_cash or is_tracker:
        strategy_equity = float(
            float(per_strategy_initial_capital) + float(realized_pnl) + strategy_m2m
        )
    else:
        if strategy_cash is None:
            raise ValueError("strategy_cash is required when shared_cash=False")
        strategy_equity = float(float(strategy_cash) + position_value)

    peak_live = float(max(float(strategy_equity_peak), strategy_equity))
    strategy_drawdown_dollars = float(max(0.0, peak_live - strategy_equity))
    strategy_drawdown_pct = (
        0.0 if peak_live <= 0.0 else float(strategy_drawdown_dollars / peak_live)
    )
    strategy_drawdown_bars_live = (
        0 if strategy_drawdown_dollars <= 0.0
        else int(strategy_drawdown_bars) + (0 if evaluation_bar_counted else 1)
    )
    return StrategyRuntimeSnapshot(
        strategy_m2m=float(strategy_m2m),
        strategy_mae=float(strategy_mae),
        strategy_mfe=float(strategy_mfe),
        strategy_equity=float(strategy_equity),
        strategy_drawdown_pct=float(strategy_drawdown_pct),
        strategy_drawdown_dollars=float(strategy_drawdown_dollars),
        strategy_drawdown_bars=int(strategy_drawdown_bars_live),
    )


def compute_runtime_unrealized_values(
    *,
    position_shares: float,
    fill_price: float,
    mark_price: float,
    side: int | float,
) -> tuple[float, float]:
    """Compute per-position runtime unrealized PnL and return percentage."""
    if float(position_shares) == 0.0 or not np.isfinite(float(fill_price)):
        return 0.0, 0.0
    if not np.isfinite(float(mark_price)):
        return 0.0, 0.0
    pnl = float(
        float(side) * float(position_shares) * (float(mark_price) - float(fill_price))
    )
    if float(fill_price) == 0.0:
        return pnl, 0.0
    pct = float(float(side) * (float(mark_price) / float(fill_price) - 1.0))
    return pnl, pct


def compute_runtime_formula_fill_price(
    *,
    fill_price: float,
    fill_price_exec: float,
    prefer_exec: bool,
) -> float:
    """Resolve the runtime FillPrice basis from raw and execution fill prices."""
    if bool(prefer_exec) and np.isfinite(float(fill_price_exec)):
        return float(fill_price_exec)
    return float(fill_price)


def resolve_runtime_formula_bar_for_mode(
    mode: str | None,
    *,
    current_bar: int,
) -> int | None:
    """Resolve a runtime expression timing mode to the formula bar it should read."""
    if mode is None:
        return None
    if mode in {"this_close", "intraday"}:
        return int(current_bar)
    if mode in {"next_open", "next_close"}:
        return int(current_bar) - 1 if int(current_bar) > 0 else None
    return None


def compute_runtime_unrealized_from_matrix(
    *,
    close_matrix: np.ndarray,
    symbol_index: int,
    current_bar: int,
    formula_bar: int,
    position_shares: float,
    fill_price: float,
    side: int | float,
) -> tuple[float, float]:
    """Compute runtime unrealized values from a close matrix and formula bar."""
    if float(position_shares) == 0.0 or not np.isfinite(float(fill_price)):
        return 0.0, 0.0
    bar_eval = int(formula_bar) if int(formula_bar) >= 0 else int(current_bar)
    close_arr = np.asarray(close_matrix)
    symbol_idx = int(symbol_index)
    if (
        close_arr.ndim != 2
        or bar_eval < 0
        or bar_eval >= close_arr.shape[0]
        or symbol_idx < 0
        or symbol_idx >= close_arr.shape[1]
    ):
        return 0.0, 0.0
    return compute_runtime_unrealized_values(
        position_shares=float(position_shares),
        fill_price=float(fill_price),
        mark_price=float(close_arr[bar_eval, symbol_idx]),
        side=side,
    )


def resolve_runtime_allocation_percentages(
    *,
    strategy_index: int,
    is_exit: float,
    prev_period_win_pct_alloc: np.ndarray,
    prev_period_loss_pct_alloc: np.ndarray,
    current_period_win_pct_alloc: np.ndarray,
    current_period_loss_pct_alloc: np.ndarray,
    win_pct_alloc: float | None = None,
    loss_pct_alloc: float | None = None,
) -> tuple[float, float]:
    """Resolve default runtime allocation win/loss percentages."""
    idx = int(strategy_index)
    if win_pct_alloc is None:
        source = (
            prev_period_win_pct_alloc
            if float(is_exit) == 0.0
            else current_period_win_pct_alloc
        )
        if 0 <= idx < len(source):
            win_pct_alloc = float(source[idx])
    if loss_pct_alloc is None:
        source = (
            prev_period_loss_pct_alloc
            if float(is_exit) == 0.0
            else current_period_loss_pct_alloc
        )
        if 0 <= idx < len(source):
            loss_pct_alloc = float(source[idx])
    if win_pct_alloc is None:
        win_pct_alloc = 0.0
    if loss_pct_alloc is None:
        loss_pct_alloc = 0.0
    return float(win_pct_alloc), float(loss_pct_alloc)


def build_runtime_expression_base_data(
    *,
    bars_held: float,
    fill_price: float,
    is_exit: float,
    unrealized_pnl: float,
    unrealized_pct: float,
    net_exp: float,
    long_exp: float,
    short_exp: float,
    gross_exp: float,
    pos_count: float,
    pending_count: float,
    equity: float,
    cash: float,
    core_pnl: float,
    strategy_equity: float,
    strategy_drawdown: float,
    strategy_m2m: float,
    strategy_mae: float,
    strategy_mfe: float,
    strategy_drawdown_dlr: float,
    strategy_drawdown_bars: float,
    strategy_bars_per_year: float,
    strategy_bars_per_quarter: float,
    strategy_bars_per_month: float,
    strategy_bars_per_week: float,
    strategy_entries: float,
    strategy_exits: float,
    strategy_wins: float,
    strategy_losses: float,
    strategy_win_pct: float,
    strategy_loss_pct: float,
    strategy_win_pct_alloc: float,
    strategy_loss_pct_alloc: float,
    t_profit: float,
    t_bars_held: float,
    exit_num: float,
    fill_qty: float,
    mae: float,
    mfe: float,
    high_since_entry: float,
    low_since_entry: float,
    close_high_since_entry: float,
    close_low_since_entry: float,
    position_shares: float,
    order_net_exp: float = 0.0,
) -> RuntimeExpressionBaseData:
    """Build the scalar runtime aliases shared by expression contexts."""
    return {
        "bars_held": float(bars_held),
        "barsheld": float(bars_held),
        "fill_price": float(fill_price),
        "fillprice": float(fill_price),
        "FillPrice": float(fill_price),
        "is_exit": float(is_exit),
        "isexit": float(is_exit),
        "unrealized_pnl": float(unrealized_pnl),
        "unrealizedpnl": float(unrealized_pnl),
        "unrealized_pct": float(unrealized_pct),
        "unrealizedpct": float(unrealized_pct),
        "NetExp": float(net_exp),
        "OrderNetExp": float(order_net_exp),
        "order_net_exp": float(order_net_exp),
        "LongExp": float(long_exp),
        "ShortExp": float(short_exp),
        "GrossExp": float(gross_exp),
        "PosCount": float(pos_count),
        "PendingCount": float(pending_count),
        "Equity": float(equity),
        "Cash": float(cash),
        "CorePnL": float(core_pnl),
        "StrategyEquity": float(strategy_equity),
        "strategy_equity": float(strategy_equity),
        "strat_equity": float(strategy_equity),
        "StrategyDrawdown": float(strategy_drawdown),
        "strategy_drawdown": float(strategy_drawdown),
        "strat_drawdown": float(strategy_drawdown),
        "StrategyDrawdownPct": float(strategy_drawdown),
        "strategy_drawdown_pct": float(strategy_drawdown),
        "strat_drawdown_pct": float(strategy_drawdown),
        "StrategyM2M": float(strategy_m2m),
        "strategy_m2m": float(strategy_m2m),
        "strat_m2m": float(strategy_m2m),
        "StrategyMAE": float(strategy_mae),
        "strategy_mae": float(strategy_mae),
        "strat_mae": float(strategy_mae),
        "StrategyMFE": float(strategy_mfe),
        "strategy_mfe": float(strategy_mfe),
        "strat_mfe": float(strategy_mfe),
        "StrategyDrawdownDlr": float(strategy_drawdown_dlr),
        "strategy_drawdown_dlr": float(strategy_drawdown_dlr),
        "strat_drawdown_dlr": float(strategy_drawdown_dlr),
        "StrategyDrawdownBars": float(strategy_drawdown_bars),
        "strategy_drawdown_bars": float(strategy_drawdown_bars),
        "strat_drawdown_bars": float(strategy_drawdown_bars),
        "StrategyBarsPerYear": float(strategy_bars_per_year),
        "strategy_bars_per_year": float(strategy_bars_per_year),
        "strat_bars_per_year": float(strategy_bars_per_year),
        "StrategyBarsPerQuarter": float(strategy_bars_per_quarter),
        "strategy_bars_per_quarter": float(strategy_bars_per_quarter),
        "strat_bars_per_quarter": float(strategy_bars_per_quarter),
        "StrategyBarsPerMonth": float(strategy_bars_per_month),
        "strategy_bars_per_month": float(strategy_bars_per_month),
        "strat_bars_per_month": float(strategy_bars_per_month),
        "StrategyBarsPerWeek": float(strategy_bars_per_week),
        "strategy_bars_per_week": float(strategy_bars_per_week),
        "strat_bars_per_week": float(strategy_bars_per_week),
        "StrategyEntries": float(strategy_entries),
        "strategy_entries": float(strategy_entries),
        "strat_entries": float(strategy_entries),
        "StrategyExits": float(strategy_exits),
        "strategy_exits": float(strategy_exits),
        "strat_exits": float(strategy_exits),
        "StrategyWins": float(strategy_wins),
        "strategy_wins": float(strategy_wins),
        "strat_wins": float(strategy_wins),
        "StrategyLosses": float(strategy_losses),
        "strategy_losses": float(strategy_losses),
        "strat_losses": float(strategy_losses),
        "StrategyWinPct": float(strategy_win_pct),
        "strategy_win_pct": float(strategy_win_pct),
        "strat_win_pct": float(strategy_win_pct),
        "StrategyLossPct": float(strategy_loss_pct),
        "strategy_loss_pct": float(strategy_loss_pct),
        "strat_loss_pct": float(strategy_loss_pct),
        "StrategyWinPctAlloc": float(strategy_win_pct_alloc),
        "strategy_win_pct_alloc": float(strategy_win_pct_alloc),
        "strat_win_pct_alloc": float(strategy_win_pct_alloc),
        "StrategyLossPctAlloc": float(strategy_loss_pct_alloc),
        "strategy_loss_pct_alloc": float(strategy_loss_pct_alloc),
        "strat_loss_pct_alloc": float(strategy_loss_pct_alloc),
        "t_profit": float(t_profit),
        "tprofit": float(t_profit),
        "last_trade_profit": float(t_profit),
        "t_bars_held": float(t_bars_held),
        "tbarsheld": float(t_bars_held),
        "last_trade_bars_held": float(t_bars_held),
        "exit_num": float(exit_num),
        "exitnum": float(exit_num),
        "fill_qty": float(fill_qty),
        "fillqty": float(fill_qty),
        "mae": float(mae),
        "mfe": float(mfe),
        "high_since_entry": float(high_since_entry),
        "highsinceentry": float(high_since_entry),
        "highest_since_entry": float(high_since_entry),
        "highestsinceentry": float(high_since_entry),
        "trailing_high": float(high_since_entry),
        "trailinghigh": float(high_since_entry),
        "trail_high": float(high_since_entry),
        "trailhigh": float(high_since_entry),
        "low_since_entry": float(low_since_entry),
        "lowsinceentry": float(low_since_entry),
        "lowest_since_entry": float(low_since_entry),
        "lowestsinceentry": float(low_since_entry),
        "trailing_low": float(low_since_entry),
        "trailinglow": float(low_since_entry),
        "trail_low": float(low_since_entry),
        "traillow": float(low_since_entry),
        "close_high_since_entry": float(close_high_since_entry),
        "closehighsinceentry": float(close_high_since_entry),
        "close_low_since_entry": float(close_low_since_entry),
        "closelowsinceentry": float(close_low_since_entry),
        "position_shares": float(position_shares),
        "positionshares": float(position_shares),
        "Shares": float(position_shares),
        "shares": float(position_shares),
    }


def build_runtime_symbol_context_data(
    *,
    base_data: Mapping[str, float | bool],
    symbol_scalars: Mapping[str, float | bool],
    bars_held: float,
    fill_price: float,
    position_shares: float,
    side: float,
    symbol_index: int,
    is_exit: float,
    fill_fraction: float | None = None,
) -> RuntimeExpressionBaseData:
    """Overlay symbol scalars and symbol-specific runtime aliases."""
    fill_fraction_value = 0.0 if fill_fraction is None else float(fill_fraction)
    data: RuntimeExpressionBaseData = dict(base_data)
    data.update(symbol_scalars)
    data["bars_held"] = float(bars_held)
    data["barsheld"] = float(bars_held)
    data["fill_price"] = float(fill_price)
    data["fillprice"] = float(fill_price)
    data["FillPrice"] = float(fill_price)
    data["position_shares"] = float(position_shares)
    data["positionshares"] = float(position_shares)
    data["Shares"] = float(position_shares)
    data["shares"] = float(position_shares)
    data["FillFraction"] = float(fill_fraction_value)
    data["fillfraction"] = float(fill_fraction_value)
    data["fill_fraction"] = float(fill_fraction_value)
    data["side"] = float(side)
    data["Side"] = float(side)
    data["symbol"] = float(symbol_index)
    data["Symbol"] = float(symbol_index)
    data["is_exit"] = float(is_exit)
    data["isexit"] = float(is_exit)
    return data


def build_runtime_symbol_views(
    *,
    matrices: Mapping[str, Any],
    symbol_index: int,
    n_bars: int,
    bar_index: int,
    include_compact: bool = True,
) -> tuple[dict[str, Any], RuntimeExpressionBaseData]:
    """Build per-symbol series views and current-bar scalars for runtime contexts."""
    from photontest.engine.strategy_clock import ClockRows

    symbol_arrays: dict[str, Any] = {}
    symbol_scalars: RuntimeExpressionBaseData = {}
    for name, value in matrices.items():
        if include_compact and isinstance(value, ClockRows):
            if 0 <= int(symbol_index) < value.shape[1]:
                series = value.column(int(symbol_index))
                symbol_arrays[str(name)] = series
                symbol_scalars[str(name)] = _runtime_scalar_at_bar(series, int(bar_index))
            continue
        if not isinstance(value, np.ndarray):
            continue
        if value.ndim == 2:
            if int(symbol_index) < 0 or int(symbol_index) >= value.shape[1]:
                continue
            series = np.asarray(value[:, int(symbol_index)])
        elif value.ndim == 1 and value.shape[0] == int(n_bars):
            series = np.asarray(value)
        else:
            continue
        if series.dtype.kind in "biuf":
            scalar = _runtime_scalar_at_bar(series, int(bar_index))
        else:
            # runtime formulas read numbers: a text matrix (e.g. futures_roll_event_id) is
            # left out; a numeric object column still converts
            try:
                scalar = _runtime_scalar_at_bar(series, int(bar_index))
            except (TypeError, ValueError, AttributeError):
                continue
        symbol_arrays[str(name)] = series
        symbol_scalars[str(name)] = scalar
    return symbol_arrays, symbol_scalars


def build_runtime_symbol_bar_context(
    *,
    matrices: Mapping[str, Any],
    base_data: Mapping[str, float | bool],
    symbol_index: int,
    n_bars: int,
    bar_index: int,
    bars_held: float,
    fill_price: float,
    position_shares: float,
    side: float,
    is_exit: float,
    fill_fraction: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    use_available_bars: bool = False,
    roc_use_available_bars: bool = False,
    own: OwnRows | None = None,
    prebuilt_views: tuple[
        dict[str, Any], RuntimeExpressionBaseData
    ] | None = None,
) -> BarContext:
    """Build a scalar expression context for one runtime symbol."""
    if prebuilt_views is None:
        symbol_arrays, symbol_scalars = build_runtime_symbol_views(
            matrices=matrices,
            symbol_index=int(symbol_index),
            n_bars=int(n_bars),
            bar_index=int(bar_index),
        )
    else:
        symbol_arrays, symbol_scalars = prebuilt_views
    symbol_data = build_runtime_symbol_context_data(
        base_data=base_data,
        symbol_scalars=symbol_scalars,
        bars_held=float(bars_held),
        fill_price=float(fill_price),
        position_shares=float(position_shares),
        fill_fraction=fill_fraction,
        side=float(side),
        symbol_index=int(symbol_index),
        is_exit=float(is_exit),
    )
    return BarContext(
        data=symbol_data,
        data_arrays=symbol_arrays,
        bar=int(bar_index),
        metadata=dict(metadata) if metadata is not None else None,
        use_available_bars=use_available_bars,
        roc_use_available_bars=roc_use_available_bars,
        own=None if own is None else own.column(int(symbol_index)),
    )


def coerce_runtime_trade_count(value: float | bool) -> int | None:
    """Coerce a runtime TradeStat count argument using driver semantics."""
    count_value = float(value)
    if not np.isfinite(count_value):
        return None
    count_int = int(count_value)
    if count_int <= 0:
        return None
    return count_int


_RUNTIME_OPTION_RAW_VALUE_UNSET = object()


def coerce_runtime_float_option(
    options: Mapping[str, Any],
    *,
    key: str,
    default: float,
    handler: str,
    fallback_action: str,
    minimum: float | None = None,
    allow_pos_inf: bool = False,
) -> tuple[float, RuntimeOptionWarning | None]:
    """Coerce a numeric runtime option and describe any warning to emit."""
    raw_value = options.get(key, default)
    try:
        value = float(default if raw_value is None else raw_value)
    except (TypeError, ValueError) as exc:
        return float(default), RuntimeOptionWarning(
            handler=str(handler),
            fallback_action=str(fallback_action),
            message=str(exc),
            exception_type=type(exc).__name__,
            expression=str(key),
        )
    is_valid = np.isfinite(value) or (allow_pos_inf and np.isposinf(value))
    if not is_valid:
        return float(default), RuntimeOptionWarning(
            handler=str(handler),
            fallback_action=str(fallback_action),
            message=f"{key} resolved to invalid numeric value ({value!r})",
            exception_type="InvalidOptionValue",
            expression=str(key),
        )
    if minimum is not None and value < minimum:
        return float(default), RuntimeOptionWarning(
            handler=str(handler),
            fallback_action=str(fallback_action),
            message=f"{key} resolved below minimum {minimum} ({value!r})",
            exception_type="InvalidOptionValue",
            expression=str(key),
        )
    return float(value), None


def coerce_runtime_int_option(
    options: Mapping[str, Any],
    *,
    key: str,
    default: int,
    handler: str,
    fallback_action: str,
    minimum: int | None = None,
    raw_value: Any = _RUNTIME_OPTION_RAW_VALUE_UNSET,
) -> tuple[int, RuntimeOptionWarning | None]:
    """Coerce an integer runtime option and describe any warning to emit."""
    source_value = (
        options.get(key, default)
        if raw_value is _RUNTIME_OPTION_RAW_VALUE_UNSET
        else raw_value
    )
    try:
        value = int(default if source_value is None else source_value)
    except (TypeError, ValueError) as exc:
        return int(default), RuntimeOptionWarning(
            handler=str(handler),
            fallback_action=str(fallback_action),
            message=str(exc),
            exception_type=type(exc).__name__,
            expression=str(key),
        )
    if minimum is not None and value < minimum:
        return int(default), RuntimeOptionWarning(
            handler=str(handler),
            fallback_action=str(fallback_action),
            message=f"{key} resolved below minimum {minimum} ({value!r})",
            exception_type="InvalidOptionValue",
            expression=str(key),
        )
    return int(value), None


def resolve_runtime_exposure_cap_value(
    *,
    cap_name: str,
    bar_index: int,
    scalar_value: float,
    vector_value: np.ndarray | None,
    warning_symbol_index: int | None = None,
) -> tuple[float, RuntimeOptionWarning | None]:
    """Resolve a scalar/vector exposure cap using driver fallback semantics."""
    bar_idx = int(bar_index)
    if vector_value is None or not (0 <= bar_idx < int(len(vector_value))):
        return float(scalar_value), None
    raw_value = float(vector_value[bar_idx])
    if raw_value >= 0.0 and (np.isfinite(raw_value) or np.isposinf(raw_value)):
        return float(raw_value), None
    return float(scalar_value), RuntimeOptionWarning(
        handler="exposure_cap_value",
        fallback_action="fallback_to_scalar_exposure_cap",
        message=f"{cap_name}[{bar_idx}] resolved to invalid exposure cap ({raw_value!r})",
        exception_type="InvalidExposureCap",
        expression=str(cap_name),
        symbol_index=warning_symbol_index,
        bar_index=bar_idx,
    )


def select_runtime_trade_records(
    records: Iterable[Any],
    *,
    symbol_filter: int | None = None,
    count_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Select dict trade records for runtime TradeStat evaluation."""
    trade_recs = [rec for rec in records if isinstance(rec, dict)]
    if symbol_filter is not None:
        trade_recs = [
            rec for rec in trade_recs if int(rec.get("symbol_idx", -1)) == symbol_filter
        ]
    if count_limit is not None:
        trade_recs = trade_recs[-count_limit:]
    return trade_recs


def build_runtime_trade_context_data(
    *,
    base_data: Mapping[str, float | bool],
    trade_record: Mapping[str, Any],
    include_legacy_aliases: bool = True,
    row_dates: Any = None,
) -> RuntimeExpressionBaseData:
    """Overlay one closed trade's scalar aliases onto symbol context data (``row_dates``: value_for_alias's grid-row
    dates for T.DateIn / T.DateOut)."""
    data: RuntimeExpressionBaseData = dict(base_data)
    for alias in FORMULA_TRADE_ALIASES:
        value = value_for_alias(alias, trade_record, row_dates)
        names = alias.aliases if include_legacy_aliases else (alias.canonical_name,)
        for name in names:
            data[name] = value
    return data


def build_runtime_trade_bar_context(
    *,
    base_context: BarContext,
    trade_record: Mapping[str, Any],
    row_dates: Any = None,
) -> BarContext:
    """Overlay closed-trade aliases while preserving runtime context links."""
    trade_data = build_runtime_trade_context_data(
        base_data=base_context.data,
        trade_record=trade_record,
        row_dates=row_dates,
    )
    return BarContext(
        data=trade_data,
        functions=base_context.functions,
        data_arrays=base_context.data_arrays,
        bar=base_context.bar,
        metadata=base_context.metadata,
        all_data_arrays=base_context.all_data_arrays,
        symbols=base_context.symbols,
        use_available_bars=base_context.use_available_bars,
        roc_use_available_bars=base_context.roc_use_available_bars,
        own=base_context.own,
    )


def aggregate_runtime_trade_stat(func_name: str, values: Iterable[float]) -> float:
    """Aggregate finite TradeStat values using RealTest-compatible names."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    low_name = str(func_name).lower()
    if low_name == "tradestatsum":
        return float(np.sum(arr))
    if low_name == "tradestatavg":
        return float(np.mean(arr))
    if low_name == "tradestatmin":
        return float(np.min(arr))
    if low_name == "tradestatmax":
        return float(np.max(arr))
    if low_name == "tradestatstddev":
        return float(np.std(arr, ddof=0))
    raise ValueError(f"Unsupported trade statistic function: {func_name}()")


__all__ = [
    "RuntimeExpressionBaseData",
    "RuntimeOptionWarning",
    "StrategyRuntimeSnapshot",
    "StrategyRuntimeSnapshotMemo",
    "StrategyRuntimeSnapshotTuple",
    "aggregate_runtime_trade_stat",
    "build_runtime_expression_base_data",
    "build_runtime_symbol_bar_context",
    "build_runtime_symbol_context_data",
    "build_runtime_symbol_views",
    "build_runtime_trade_bar_context",
    "build_runtime_trade_context_data",
    "coerce_runtime_float_option",
    "coerce_runtime_int_option",
    "coerce_runtime_trade_count",
    "compute_runtime_formula_fill_price",
    "compute_runtime_unrealized_from_matrix",
    "compute_runtime_unrealized_values",
    "compute_strategy_runtime_snapshot",
    "format_runtime_warning",
    "resolve_runtime_allocation_percentages",
    "resolve_runtime_exposure_cap_value",
    "resolve_runtime_formula_bar_for_mode",
    "resolve_runtime_strategy_cash",
    "resolve_runtime_trade_excursion_values",
    "runtime_expression_text",
    "select_runtime_trade_records",
    "validate_target_runtime_identifiers",
]
