"""Compare finalized Python/Rust results without collapsing partial-exit pieces."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import zip_longest
import math
from numbers import Real
import os
from typing import Any, Callable, Literal


@dataclass(frozen=True)
class ExpectedDifference:
    """Allow only named candidate values on a selected trade piece.

    Supply all three identity fields, or a predicate on the candidate trade
    (including its ``strategy``). Extra, unlisted differences still fail.
    """
    candidate_values: dict[str, Any]
    strategy: str | None = None
    symbol: str | None = None
    entry_timestamp: Any = None
    predicate: Callable[[dict[str, Any]], bool] | None = None

    def __post_init__(self):
        if not self.candidate_values:
            raise ValueError("expected differences require candidate values")
        if self.predicate is None and any(value is None for value in (
            self.strategy, self.symbol, self.entry_timestamp
        )):
            raise ValueError("select a strategy, symbol and entry timestamp, or a predicate")


@dataclass
class CompareReport:
    passed: bool = False
    reference_events: int = 0
    candidate_events: int = 0
    matched_events: int = 0
    expected_events: int = 0
    first_difference: dict[str, Any] | None = None
    per_strategy: dict[str, dict[str, Any]] = field(default_factory=dict)
    equity: dict[str, dict[str, Any]] = field(default_factory=dict)
    accounting_errors: list[str] = field(default_factory=list)
    accounting_skipped: list[str] = field(default_factory=list)
    unmatched_expectations: list[int] = field(default_factory=list)

    def text(self) -> str:
        lines = [f"{'PASS' if self.passed else 'FAIL'}: {self.matched_events}/"
                 f"{max(self.reference_events, self.candidate_events)} matched trade events "
                 f"({self.expected_events} expected differences)"]
        for name, row in self.per_strategy.items():
            curve = self.equity.get(name, {})
            lines.append(f"  {name}: {row['matched_pct']:.2f}% matched; "
                         f"final equity difference {curve.get('final_difference', 'n/a')}")
        if self.first_difference is not None:
            event = self.first_difference
            lines.append(f"  first difference: {event['strategy']} {event['key']} "
                         f"piece {event['piece']}: {', '.join(event['fields'])}")
        lines.extend(f"  accounting: {error}" for error in self.accounting_errors)
        lines.extend(f"  skipped: {reason}" for reason in self.accounting_skipped)
        if self.unmatched_expectations:
            lines.append(f"  unmatched expectations: {self.unmatched_expectations}")
        return "\n".join(lines)


def _timestamp(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.isoformat()
    return value


def _trade_time(trade: dict, row: dict, which: str) -> Any:
    if trade.get(f"{which}_timestamp") is not None:
        return _timestamp(trade[f"{which}_timestamp"])
    index = trade.get(f"{which}_date")
    dates = row.get("bar_dates", ())
    if isinstance(index, int) and 0 <= index < len(dates):
        return _timestamp(dates[index])
    return _timestamp(index)


def _rows(result: Any) -> dict[str, dict]:
    items = [result] if isinstance(result, dict) else result
    rows = {}
    for row in items:
        name = str(row.get("strategy_name", row.get("name", "")))
        if name in rows:
            raise ValueError(f"duplicate strategy name: {name}")
        rows[name] = row
    return rows


def _events(rows: dict[str, dict]) -> dict[tuple, list[dict]]:
    groups = defaultdict(list)
    for name, row in rows.items():
        if name == "PORTFOLIO":
            continue  # Its trades repeat the non-tracker strategy records.
        for trade in row.get("trades", ()):
            event = {**trade, "strategy": name,
                     "entry_timestamp": _trade_time(trade, row, "entry"),
                     "exit_timestamp": _trade_time(trade, row, "exit")}
            key = (name, event.get("symbol"), event.get("side"), event["entry_timestamp"])
            groups[key].append(event)
    return groups


EXACT_ENV = "PHOTON_RUST_COMPARE_EXACT"


def exact_from_env() -> bool:
    """Discovery switch: ``PHOTON_RUST_COMPARE_EXACT=1`` makes every comparison exact."""
    return os.environ.get(EXACT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _equal(a: Any, b: Any, tolerance: float | None) -> bool:
    """A ``None`` tolerance is exact: ``==``, with NaN equal to NaN."""
    if isinstance(a, Real) and isinstance(b, Real):
        if tolerance is None:
            return a == b or (math.isnan(a) and math.isnan(b))
        return (math.isfinite(a) and math.isfinite(b)
                and math.isclose(a, b, rel_tol=tolerance, abs_tol=1e-9))
    return a == b


def _field_equal(name: str, a: Any, b: Any, tolerance: float | None) -> bool:
    if name in {"entry_timestamp", "exit_timestamp"}:
        return _timestamp(a) == _timestamp(b)
    return _equal(a, b, tolerance)


def _curve_difference(a: Any, b: Any, tolerance: float | None) -> dict[str, Any]:
    a, b = list(a), list(b)
    pairs = list(zip(a, b))
    finite = all(math.isfinite(x) and math.isfinite(y) for x, y in pairs)
    relative = [abs(y - x) / max(abs(x), 1e-9) for x, y in pairs] if finite else [math.inf]
    return {
        "max_relative_difference": max(relative, default=0.) if len(a) == len(b) else math.inf,
        "final_difference": b[-1] - a[-1] if a and b else (0. if not a and not b else math.inf),
        "final_relative_difference": abs(b[-1] - a[-1]) / max(abs(a[-1]), 1e-9)
        if a and b and finite else (0. if not a and not b else math.inf),
        "matches": len(a) == len(b) and all(_equal(x, y, tolerance) for x, y in pairs),
    }


def _portfolio(rows: dict[str, dict]) -> dict:
    if "PORTFOLIO" in rows:
        return rows["PORTFOLIO"]
    if len(rows) == 1:
        row = next(iter(rows.values()))
        return {**row, "equity_curve": row.get("portfolio_equity_curve", row.get("equity_curve", ()))}
    return {}


def _accounting(rows: dict[str, dict], tolerance: float | None) -> tuple[list[str], list[str]]:
    errors, skipped = [], []
    portfolio = _portfolio(rows)
    curve = list(portfolio.get("equity_curve", ()))
    owners = {name: row for name, row in rows.items()
              if name != "PORTFOLIO" and not row.get("is_tracker", False)}
    net_curves = [list(row["equity_curve_alloc_net"]) for row in owners.values()
                  if "equity_curve_alloc_net" in row]
    # One strategy (alone, or with its PORTFOLIO row from return_portfolio) has no UNALLOCATED_CASH row.
    solo_rows = [row for name, row in rows.items() if name != "PORTFOLIO"]
    solo = len(solo_rows) == 1
    partial_solo = solo and solo_rows[0].get("equity_curve_role") == "strategy_attribution"
    account_interest = (portfolio.get("account_interest_curve", [0.0] * len(curve))
                        if solo else [0.0] * len(curve))
    if partial_solo:
        skipped.append("net attribution identity: single attribution result omits account remainder")
    elif curve and owners and len(net_curves) == len(owners):
        if any(len(net) != len(curve) for net in net_curves) or len(account_interest) != len(curve):
            errors.append("net attribution curve lengths differ from portfolio")
        # A solo result omits the UNALLOCATED_CASH row. Shared balance interest
        # belongs to that account remainder, independently of strategy attribution.
        elif any(not _equal(sum(values) + carry, total, tolerance)
                 for values, total, carry in zip(zip(*net_curves), curve, account_interest)):
            errors.append("sum of strategy net attribution differs from portfolio equity")
    else:
        skipped.append("net attribution identity: portfolio or strategy net curves unavailable")

    summary = portfolio.get("account_summary") or {}
    if summary and curve and summary.get("free_cash") is not None and summary.get("position_mark_value") is not None:
        closure = float(summary["free_cash"]) + float(summary["position_mark_value"])
        if not _equal(closure, float(curve[-1]), tolerance):
            errors.append(f"account closure: free cash + position marks {closure} != final equity {curve[-1]}")
    elif summary:
        skipped.append("account closure: free cash or position marks unavailable")
    mark = summary.get("position_mark_value")
    exposure = portfolio.get("gross_exposure_frac", ())
    open_positions = bool(len(exposure) and not _equal(exposure[-1], 0., tolerance))
    for name, row in rows.items():
        if name in {"PORTFOLIO", "UNALLOCATED_CASH"}:
            continue
        net = row.get("equity_curve_alloc_net", ())
        # A tracker's positions are off the account, so the account's marks and exposure miss them.
        own_exposure = row.get("gross_exposure_frac", ())
        own_open = bool(len(own_exposure) and not _equal(own_exposure[-1], 0., tolerance))
        if not len(net) or "initial_capital" not in row:
            skipped.append(f"{name}: trade PnL identity needs net curve and initial capital")
        elif mark is None:
            skipped.append(f"{name}: trade PnL identity needs final position marks")
        elif open_positions or own_open or not _equal(mark, 0., tolerance):
            skipped.append(f"{name}: trade PnL identity unavailable with open positions")
        else:
            # PnL already includes dividends; signed funding is reported separately, as the row's funding cash flow
            # (with every position closed the per-trade funding_accrual pieces add up to it: counting both would
            # count the funding twice).
            pnl = sum(t.get("pnl", 0.) for t in row.get("trades", ()))
            # A target strategy's closed FIFO pieces are its trades (E7).
            pnl += sum(e["net_pnl"] for e in (row.get("target") or {}).get("trade_episodes", ()))
            pnl += row.get("funding_cash_flow", 0.)
            pnl += row.get("interest_cash_flow", 0.)
            # Authored costs are already in trade PnL; supplied legacy roll carry is not.
            if "roll_cash_flow" in row:
                pnl += row["roll_cash_flow"] + sum(t.get("roll_costs", 0.) for t in row.get("trades", ()))
            net_change = net[-1] - row["initial_capital"]
            if not _equal(pnl, net_change, tolerance):
                errors.append(f"{name}: trade PnL {pnl} differs from net attribution change {net_change}")
    return errors, skipped


def _carry_differences(reference: dict[str, dict], candidate: dict[str, dict],
                       tolerance: float | None) -> list[str]:
    differences = []
    for name in dict.fromkeys([*reference, *candidate]):
        left, right = reference.get(name, {}), candidate.get(name, {})
        for field_name in ("interest_cash_flow", "roll_cash_flow", "funding_cash_flow",
                           "account_interest_curve"):
            if (field_name in left) != (field_name in right):
                differences.append(f"{name}.{field_name} presence differs")
                continue
            if field_name not in left:
                continue
            a, b = left[field_name], right[field_name]
            if field_name == "account_interest_curve":
                matches = _curve_difference(a, b, tolerance)["matches"]
            else:
                matches = _equal(a, b, tolerance)
            if not matches:
                differences.append(f"{name}.{field_name} differs")
    return differences


def _nested_difference(a: Any, b: Any, tolerance: float | None, path: str) -> str | None:
    """The first difference of two nested result payloads (dicts, sequences, numbers), or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return f"{path}: keys differ {sorted(map(str, set(a) ^ set(b)))[:4]}"
        for key in a:
            found = _nested_difference(a[key], b[key], tolerance, f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: {len(a)} items vs {len(b)}"
        for k, (x, y) in enumerate(zip(a, b)):
            found = _nested_difference(x, y, tolerance, f"{path}[{k}]")
            if found:
                return found
        return None
    return None if _equal(a, b, tolerance) else f"{path}: {a!r} vs {b!r}"


def _target_differences(reference: dict[str, dict], candidate: dict[str, dict], tolerance: float | None) -> list[str]:
    """The ``target`` payload of a target-mode run is part of the result (E7)."""
    out = []
    for name in dict.fromkeys([*reference, *candidate]):
        a, b = reference.get(name, {}).get("target"), candidate.get(name, {}).get("target")
        if a is None and b is None:
            continue
        found = "one side has no target payload" if a is None or b is None else _nested_difference(a, b, tolerance, "target")
        if found:
            out.append(f"{name}: {found}")
    return out


def compare_results(
    reference: Any, candidate: Any, *, kind: Literal["case", "book"] = "case",
    float_rel: float = 1e-6, expected: list[ExpectedDifference] | None = None,
    exact: bool | None = None,
) -> CompareReport:
    """Compare strict cases or screen books (99% events, 1% final account equity).

    Counts use the larger side, so extra candidate events lower the match rate.
    Case mode compares every exposed trade field, every ordered exit piece and
    all curves. Book event matches use identity plus exit timestamp, irrespective
    of price/quantity. Accounting and unused expectations fail either mode.
    Expected differences waive only named trade fields, never equity/accounting.
    ``exact=True`` makes reference-versus-candidate numbers equal by ``==`` (NaN
    equals NaN); the candidate's internal accounting identities keep ``float_rel``.
    ``exact=None`` reads the ``PHOTON_RUST_COMPARE_EXACT`` switch.
    """
    if kind not in {"case", "book"}:
        raise ValueError("kind must be 'case' or 'book'")
    if not math.isfinite(float_rel) or float_rel < 0:
        raise ValueError("float_rel must be finite and nonnegative")
    if exact is None:
        exact = exact_from_env()
    # The candidate's own accounting identities re-add many floats in a new order, so they keep
    # the tolerance; exact mode applies to every Python-versus-Rust value.
    identity_rel = float_rel
    if exact:
        float_rel = None
    expected = list(expected or ())
    used = set()
    report = CompareReport()
    ref_rows, cand_rows = _rows(reference), _rows(candidate)
    ref_events, cand_events = _events(ref_rows), _events(cand_rows)
    names = list(dict.fromkeys([*ref_rows, *cand_rows]))
    for name in names:
        if name != "PORTFOLIO":
            report.per_strategy[name] = dict(reference_events=0, candidate_events=0,
                                             matched_events=0, expected_events=0)
    for key in dict.fromkeys([*ref_events, *cand_events]):
        left, right = ref_events.get(key, []), cand_events.get(key, [])
        stats = report.per_strategy[key[0]]
        stats["reference_events"] += len(left)
        stats["candidate_events"] += len(right)
        # Screening counts individual occurrences, including repeated timestamps.
        if kind == "book":
            exits_a = Counter(t["exit_timestamp"] for t in left)
            exits_b = Counter(t["exit_timestamp"] for t in right)
            stats["matched_events"] += sum((exits_a & exits_b).values())
            missing_exits, extra_exits = exits_a - exits_b, exits_b - exits_a
        for piece, (a, b) in enumerate(zip_longest(left, right)):
            fields = (["missing event"] if a is None or b is None else [
                f for f in sorted(a.keys() | b.keys())
                if f not in {"entry_date", "exit_date"} and (
                    f not in a or f not in b or not _field_equal(f, a[f], b[f], float_rel))])
            allowed = set()
            if a is not None and b is not None and fields:
                for i, difference in enumerate(expected):
                    selects = (
                        (difference.strategy is None or difference.strategy == b["strategy"])
                        and (difference.symbol is None or difference.symbol == b.get("symbol"))
                        and (difference.entry_timestamp is None or
                             _timestamp(difference.entry_timestamp) == b["entry_timestamp"])
                        and (difference.predicate is None or difference.predicate(b)))
                    values = difference.candidate_values
                    if selects and set(values).intersection(fields) and all(
                        f in b and _field_equal(f, b[f], value, float_rel) for f, value in values.items()
                    ):
                        allowed.update(values)
                        used.add(i)
            remaining = [f for f in fields if f not in allowed]
            if kind == "case" and not remaining:
                stats["matched_events"] += 1
            if fields and not remaining:
                stats["expected_events"] += 1
                if (kind == "book" and missing_exits[a["exit_timestamp"]]
                        and extra_exits[b["exit_timestamp"]]):
                    stats["matched_events"] += 1
                    missing_exits[a["exit_timestamp"]] -= 1
                    extra_exits[b["exit_timestamp"]] -= 1
            if remaining and report.first_difference is None:
                report.first_difference = dict(strategy=key[0], key=key, piece=piece,
                                               fields=remaining, reference=a, candidate=b)
    for stats in report.per_strategy.values():
        count = max(stats["reference_events"], stats["candidate_events"])
        stats["matched_pct"] = 100. * stats["matched_events"] / count if count else 100.
        for field_name in ("reference_events", "candidate_events", "matched_events", "expected_events"):
            setattr(report, field_name, getattr(report, field_name) + stats[field_name])
    curves_match = True
    for name in names:
        a, b = ref_rows.get(name, {}), cand_rows.get(name, {})
        if not a or not b:
            curves_match = False
        metrics = _curve_difference(a.get("equity_curve", ()), b.get("equity_curve", ()), float_rel)
        report.equity[name] = metrics
        curves_match &= metrics["matches"]
        for curve_name in ("equity_curve_alloc", "equity_curve_alloc_net"):
            if curve_name in a or curve_name in b:
                extra = _curve_difference(a.get(curve_name, ()), b.get(curve_name, ()), float_rel)
                metrics[curve_name] = extra
                curves_match &= extra["matches"]
        if "bar_dates" in a or "bar_dates" in b:
            curves_match &= (list(map(_timestamp, a.get("bar_dates", ())))
                             == list(map(_timestamp, b.get("bar_dates", ()))))
    port_a, port_b = _portfolio(ref_rows), _portfolio(cand_rows)
    portfolio_metrics = _curve_difference(port_a.get("equity_curve", ()),
                                          port_b.get("equity_curve", ()), float_rel)
    report.equity["PORTFOLIO"] = portfolio_metrics
    curves_match &= portfolio_metrics["matches"]
    report.accounting_errors, report.accounting_skipped = _accounting(cand_rows, identity_rel)
    report.accounting_errors.extend(_carry_differences(ref_rows, cand_rows, float_rel))
    report.accounting_errors.extend(_target_differences(ref_rows, cand_rows, float_rel))
    report.unmatched_expectations = [i for i in range(len(expected)) if i not in used]
    count = max(report.reference_events, report.candidate_events)
    events_match = report.matched_events == count if kind == "case" else (
        count == 0 or report.matched_events / count >= .99)
    equity_match = curves_match if kind == "case" else (
        bool(len(port_a.get("equity_curve", ())) and len(port_b.get("equity_curve", ())))
        and portfolio_metrics["final_relative_difference"] <= .01 + 1e-12)
    report.passed = bool(events_match and equity_match and not report.accounting_errors
                         and not report.unmatched_expectations)
    return report
