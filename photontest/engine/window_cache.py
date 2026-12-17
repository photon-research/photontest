"""Session-owned reuse of causal expressions over unchanged exact input rows.

Without ``incremental_preparation`` only expression evaluation skips a stored prefix. With it,
expressions and some indicator families extend from stored rows and state (``tf_resolve``,
``incremental_indicators``); an output is kept between steps only when it pays for its memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photontest.engine.program_diff import row_hashes
from photontest.engine.state_digest import state_digest
from photontest.expr_ast import (
    BinOp, Compare, CrossAgg, Expr, FuncCall, Number, Offset, UnaryOp, Variable,
)

# These functions depend on their operands at the evaluated row. Calls which
# resolve to an existing indicator matrix are also row reads, whatever kernel
# produced that matrix. Unknown and history-dependent calls retain full evaluation.
# An output is kept for the next step only when evaluating it in full costs at least this many seconds
# (summed over setup threads) per GB it holds. On the daily + 1h crypto research book 6 keeps 0.55 GB
# (2.8 GB when everything is kept) and holds a step's peak under 8 GB; preparation 6.5 s vs 7.3 s off.
STORE_MIN_SECONDS_PER_GB = 6.0


def worth_keeping(seconds: float | None, nbytes: int) -> bool:
    """Whether an output whose full evaluation took ``seconds`` pays for keeping ``nbytes``."""
    return seconds is not None and seconds >= STORE_MIN_SECONDS_PER_GB * nbytes / 2**30


_ROW_FUNCTIONS = frozenset({
    "exp", "sign", "inset", "rescale", "rt_sin", "rt_cos", "rt_tan",
    "rt_nthofmonth", "rt_days", "rt_top", "rt_date_day", "rt_date_month",
    "if", "not", "min", "max", "rt_min", "rt_max", "clamp", "abs", "rt_round", "sqrt", "log",
    "cdf", "icdf", "pow", "nz", "nonan", "isnan", "sqr", "sin", "cos",
    "tan", "asin", "acos", "atan", "rt_asin", "rt_acos", "rt_atan",
    "arcsin", "arccos", "arctan", "tanh", "logit", "nthofmonth",
})
_ROW_CROSS = frozenset({
    "rank", "denserank", "rtdenserank", "pctrank", "rtpctrank", "avg", "sum",
    "count", "std", "median", "highest", "lowest", "zscore", "oneperdate",
})


def expression_dependencies(expression: Expr, matrix_names) -> set[str] | None:
    """Proven matrix reads, or None when prefix causality is not established."""
    from photontest.engine.indicator_registry import ast_to_indicator_name

    names = {name.lower(): name for name in matrix_names}
    dependencies: set[str] = set()
    def read(name: str) -> bool:
        actual = name if name in matrix_names else names.get(name.lower())
        if actual is None:
            return False
        dependencies.add(actual)
        return True
    def causal(node: Expr) -> bool:
        if isinstance(node, Number):
            return True
        if isinstance(node, Variable):
            return node.name.lower() in {"true", "false", "nan", "inf"} or read(node.name)
        if isinstance(node, Offset):
            return (isinstance(node.n, Number) and np.isfinite(node.n.value)
                    and node.n.value >= 0 and node.n.value == int(node.n.value)
                    and causal(node.expr))
        if isinstance(node, (BinOp, Compare)):
            return causal(node.left) and causal(node.right)
        if isinstance(node, UnaryOp):
            return causal(node.operand)
        if isinstance(node, FuncCall):
            try:
                indicator = ast_to_indicator_name(node.name.lower(), list(node.args))
            except (ValueError, TypeError, OverflowError):
                return False
            if indicator is not None and indicator in matrix_names:
                return read(indicator)
            if node.name.lower() == "nthofmonth" and not read("TradingDayOfMonth"):
                return False
            # Literal counts keep scalar-parameter semantics explicit.
            if node.name.lower() == "round":
                return (len(node.args) <= 1 or isinstance(node.args[1], Number)) and all(causal(arg) for arg in node.args)
            if node.name.lower() in {"minn", "maxn"}:
                return bool(node.args) and isinstance(node.args[0], Number) and all(causal(arg) for arg in node.args)
            return node.name.lower() in _ROW_FUNCTIONS and all(causal(arg) for arg in node.args)
        if isinstance(node, CrossAgg):
            if "is_in_universe" in matrix_names:
                dependencies.add("is_in_universe")
            return node.func.lstrip("#").lower() in _ROW_CROSS and all(causal(arg) for arg in node.args)
        return False
    return dependencies if causal(expression) else None


def causal_expression(expression: Expr, matrix_names) -> bool:
    return expression_dependencies(expression, matrix_names) is not None


@dataclass(frozen=True)
class _Entry:
    metadata: str
    hashes: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    rows: int
    costs: dict[str, float] = field(default_factory=dict)  # seconds of a full evaluation per output


class _Evaluation:
    def __init__(self, owner, slot, metadata, hashes, rows, old, first_changed, prefixes, dependencies=None):
        self.owner, self.slot = owner, slot
        self.metadata, self.hashes, self.rows = metadata, hashes, rows
        self.old, self.first_changed = old, first_changed
        self.prefixes = prefixes
        self.dependencies = dict(dependencies or {})
        self.owned: set[int] = set()

    def reads(self, key: str) -> set[str]:
        return set(self.dependencies.get(key) or ())

    def extended(self, key: str, output: np.ndarray | None = None) -> None:
        """Record an output extended from its stored prefix (step report); ``output`` is a view of a
        buffer the cache owns, which ``commit`` stores without copying."""
        self.owner.report["extended"].add(key)
        if output is not None:
            self.owned.add(id(output))

    def reused(self, key: str, output: np.ndarray) -> None:
        """Record an output whose inputs did not change: the stored array is the result, kept as is."""
        self.owner.report["reused"].add(key)
        self.owned.add(id(output))

    def fallback(self, key: str, reason: str) -> None:
        """Record why an output was evaluated over the whole history instead (step report)."""
        self.owner.report["fallbacks"][key] = reason

    def cost(self, key: str) -> float | None:
        """Seconds a full evaluation of the stored output took (None: unknown)."""
        return None if self.old is None else getattr(self.old, "costs", {}).get(key)

    def prefix(self, key: str) -> tuple[np.ndarray | None, int]:
        value = None if self.old is None else self.old.outputs.get(key)
        return value, 0 if value is None else self.prefixes.get(key, self.first_changed)

    def commit(self, outputs: dict[str, np.ndarray], input_ids: set[int],
               costs: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        stored = {}
        seen: set[int] = set()
        for key, value in outputs.items():
            # Two keys never share one array: an owned buffer grows in place for one key only.
            if id(value) in seen:
                value = value.copy()
            seen.add(id(value))
            # A variable expression may return an input array/view. Do not retain
            # writable inputs or freeze a producer cache owned by the caller.
            if (value.base is not None and id(value) not in self.owned) or id(value) in input_ids:
                value = value.copy()
            value.setflags(write=False)
            stored[key] = value
        self.owner._entries[self.slot] = _Entry(self.metadata, self.hashes, stored, self.rows, dict(costs or {}))
        return stored


class SessionExpressionCache:
    def __init__(self) -> None:
        self._entries: dict[Any, _Entry] = {}
        self._used: set[Any] = set()
        self.report: dict[str, Any] = {"extended": set(), "reused": set(), "fallbacks": {}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("report", {"extended": set(), "reused": set(), "fallbacks": {}})
        # NumPy pickle restores writable arrays. Freeze the newly decoded
        # outputs before an advance can share them with its private fork.
        for entry in self._entries.values():
            for value in entry.outputs.values():
                value.setflags(write=False)

    def fork(self) -> "SessionExpressionCache":
        """Private advance state; published arrays and entries stay immutable."""
        clone = SessionExpressionCache()
        clone._entries = dict(self._entries)
        return clone  # with a fresh step report

    def finish(self) -> None:
        self._entries = {key: value for key, value in self._entries.items() if key in self._used}
        self._used.clear()

    @property
    def nbytes(self) -> int:
        arrays = {id(value): value for entry in self._entries.values()
                  for value in (*entry.hashes.values(), *entry.outputs.values())}
        return sum(value.nbytes for value in arrays.values())

    def begin(self, slot: Any, metadata: Any, dates: np.ndarray,
              matrices: dict[str, np.ndarray],
              dependencies: dict[str, set[str]] | None = None,
              row_hash_memo: dict[int, np.ndarray] | None = None) -> _Evaluation:
        """``row_hash_memo`` shares input row hashes between calls that hash the same arrays (keyed by
        ``id``: the caller keeps the arrays alive and unchanged while it uses the memo)."""
        self._used.add(slot)
        digest = state_digest(metadata)
        hashes = {"__dates__": row_hashes(dates)}
        by_identity = {} if row_hash_memo is None else row_hash_memo
        for name, matrix in sorted(matrices.items()):
            identity = id(matrix)
            if identity not in by_identity:
                by_identity[identity] = row_hashes(matrix)
            hashes[name] = by_identity[identity]
        rows = len(dates)
        old = self._entries.get(slot)
        first = 0
        prefixes = {}
        if old is not None and old.metadata == digest and old.hashes.keys() == hashes.keys():
            common = min(old.rows, rows)
            changes = {}
            for name, current in hashes.items():
                changed = np.flatnonzero(old.hashes[name][:common] != current[:common])
                changes[name] = int(changed[0]) if len(changed) else common
            first = min(changes.values())
            prefixes = {
                key: min(changes[name] for name in {"__dates__", *reads})
                for key, reads in (dependencies or {}).items()
            }
            # Shrinking history changes terminal/global semantics: use the full path.
            if rows < old.rows:
                first = 0
                prefixes = {}
        else:
            old = None
        return _Evaluation(self, slot, digest, hashes, rows, old, first, prefixes, dependencies)
