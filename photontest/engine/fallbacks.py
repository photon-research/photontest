"""Money-path fallback policy (Invariant I1).

The V3 engine already routes every money-path eval failure through a structured
warning payload ({handler, fallback_action, bar, symbol, strategy, expression,
exception_type, message}). This module is the COUNTING + POLICY layer over that
bridge: it tallies fallbacks so a NaN-fallback is a logged, counted event — never
an invisible False. It does NOT replace the warning sink; it consumes its payloads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Perf/advisory fallback_action values that are NOT money-path fallbacks.
# (HEAD emits native_promotion_recommended as a perf hint at run.py:932.)
_NON_MONEY_PATH_ACTIONS = frozenset({
    "native_promotion_recommended",
})
# Notes that change no number: "info" lines (for example data that ends before the last session
# close) and "options" warnings (an option that does nothing in this configuration). They are
# reported with the warnings but never raise under strict_exceptions.
ADVISORY_STAGES = frozenset({"info", "options"})
# Stages that are advisory, never a money-path fallback.
_NON_MONEY_PATH_STAGES = frozenset({"performance"}) | ADVISORY_STAGES


def is_money_path_fallback(payload: dict[str, Any]) -> bool:
    """True iff a structured warning payload is a real money-path fallback
    (i.e. a sizing/cash/fill/exit/data fallback), NOT a perf/advisory hint."""
    stage = str(payload.get("stage", "")).strip().lower()
    action = str(payload.get("fallback_action", "continued"))
    if stage in _NON_MONEY_PATH_STAGES:
        return False
    if action in _NON_MONEY_PATH_ACTIONS:
        return False
    return True


def exec_ignored_notes(strategies: Any) -> list[dict[str, Any]]:
    """DECISIONS 196: one "info" line per strategy with an IBKR execution algo, which the backtest
    ignores (its entries fill as their market or limit type); emitted the same way by both cores."""
    return [{"stage": "info", "handler": "exec_ignored_in_backtest", "strategy": strategy.name,
             "exception_type": "Info", "fallback_action": "filled_as_base_order_type",
             "message": f"exec ignored in backtest: {strategy.name} {strategy.exec['algo']}"}
            for strategy in strategies if getattr(strategy, "exec", None)]


def money_path_fallbacks(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [p for p in payloads if is_money_path_fallback(p)]


def _key(payload: dict[str, Any]) -> tuple[str, str]:
    return (str(payload.get("handler", "unknown")),
            str(payload.get("fallback_action", "continued")))


@dataclass(slots=True)
class FallbackCounter:
    """Tally money-path fallback payloads by (handler, fallback_action)."""
    counts: dict[tuple[str, str], int] = field(default_factory=dict)

    def record(self, payload: dict[str, Any]) -> None:
        # FallbackCounter.record is the low-level tally; callers feed it already-
        # filtered money-path payloads. (fallback_summary does the filtering.)
        k = _key(payload)
        self.counts[k] = self.counts.get(k, 0) + 1

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def as_summary(self) -> dict[str, int]:
        return {f"{h}/{a}": n for (h, a), n in sorted(self.counts.items())}


def fallback_summary(payloads: list[dict[str, Any]]) -> dict[str, int]:
    """Summarize ONLY money-path fallbacks (perf advisories excluded)."""
    counter = FallbackCounter()
    for p in money_path_fallbacks(payloads):
        counter.record(p)
    return counter.as_summary()






__all__ = ["ADVISORY_STAGES", "FallbackCounter", "fallback_summary",
           "is_money_path_fallback", "money_path_fallbacks"]
