"""Compare a fresh Rust run with the accepted result in a reference pack."""

from __future__ import annotations

import datetime
import json
import math
import os
import stat
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from photontest import doctor, reference

BOOK_METRIC_LIMITS = {"Sharpe": 0.09, "ROR": 0.009, "MaxDD": 0.9}
BOOK_MATCH_MIN = 0.99
UNMATCHED_MONEY_LIMIT = 0.01
PRICE_MOVE_LIMIT = 0.01
MATCHED_MONEY_LIMIT = 0.01
STRATEGY_TRADE_MIN = 100
STRATEGY_MATCH_MIN = 0.95
STRATEGY_SHARPE_LIMIT = 0.10
ONE_BP = 0.0001

_KEY_END = reference.TRADE_COLUMNS.index("qty")
_PNL = reference.TRADE_COLUMNS.index("pnl")


@dataclass
class _TradeChanges:
    old_count: int = 0
    new_count: int = 0
    matched: int = 0
    old_money: float = 0.0
    new_money: float = 0.0
    old_unmatched_money: float = 0.0
    new_unmatched_money: float = 0.0
    matched_money_change: float = 0.0
    price_moves: int = 0
    quantity_moves: int = 0


def _above(value: float, limit: float) -> bool:
    # Stay on the boundary when subtraction or summation introduces floating-point noise.
    return value > limit and not math.isclose(value, limit, rel_tol=1e-10)


def _moved_by_bp(old: float | None, new: float | None) -> bool:
    if old is None or new is None:
        return old is not new
    return _above(abs(new - old), abs(old) * ONE_BP)


def _by_key(trades: list[list]) -> dict[tuple, list[list]]:
    groups = defaultdict(list)
    for row in trades:
        if len(row) != len(reference.TRADE_COLUMNS):
            raise ValueError("broken pack: invalid trade row length")
        groups[tuple(row[:_KEY_END])].append(row)
    return groups


def _sort_key(row: list) -> tuple:
    return tuple((value is not None, value) for value in row[_KEY_END:_PNL])


def _trade_changes(old: list[list], new: list[list]) -> dict[str, _TradeChanges]:
    before, after = _by_key(old), _by_key(new)
    strategies = defaultdict(_TradeChanges)
    for key in sorted(before.keys() | after.keys()):
        old_rows, new_rows = before.get(key, []), after.get(key, [])
        if len(old_rows) > 1:
            old_rows.sort(key=_sort_key)
        if len(new_rows) > 1:
            new_rows.sort(key=_sort_key)
        changes = strategies[key[0]]
        matched = min(len(old_rows), len(new_rows))
        changes.old_count += len(old_rows)
        changes.new_count += len(new_rows)
        changes.matched += matched
        changes.old_money += sum(abs(row[_PNL] or 0) for row in old_rows)
        changes.new_money += sum(abs(row[_PNL] or 0) for row in new_rows)
        changes.old_unmatched_money += sum(abs(row[_PNL] or 0) for row in old_rows[matched:])
        changes.new_unmatched_money += sum(abs(row[_PNL] or 0) for row in new_rows[matched:])
        for old_row, new_row in zip(old_rows, new_rows):
            old_qty, old_entry, old_exit, old_pnl = old_row[_KEY_END:]
            new_qty, new_entry, new_exit, new_pnl = new_row[_KEY_END:]
            changes.price_moves += _moved_by_bp(old_entry, new_entry) or _moved_by_bp(old_exit, new_exit)
            changes.quantity_moves += _moved_by_bp(old_qty, new_qty)
            changes.matched_money_change += abs((new_pnl or 0) - (old_pnl or 0))
    return strategies


def _match_rate(matched: int, old_count: int, new_count: int) -> float:
    count = max(old_count, new_count)
    return matched / count if count else 1.0


def _book_metrics(metrics: dict) -> dict | None:
    if "PORTFOLIO" in metrics:
        return metrics["PORTFOLIO"]
    return next(iter(metrics.values())) if len(metrics) == 1 else None


def _check(name, old, new, limit, rule, failed, *, percent=False) -> dict:
    return {"name": name, "old": old, "new": new, "limit": limit, "rule": rule, "failed": failed, "percent": percent}


def _metric_check(name: str, old: float | None, new: float | None, limit: float) -> dict:
    failed = old is not new if old is None or new is None else _above(abs(new - old), limit)
    return _check(name, old, new, limit, "max absolute change", failed)


def compare_results(expected: dict, actual: dict) -> dict:
    """Measure material changes between two canonical reference result summaries."""
    old_trades, new_trades = expected["trades"], actual["trades"]
    old_metrics, new_metrics = expected["metrics"], actual["metrics"]
    old_book, new_book = _book_metrics(old_metrics), _book_metrics(new_metrics)
    strategies = _trade_changes(old_trades, new_trades)
    matched = sum(change.matched for change in strategies.values())
    match_rate = _match_rate(matched, len(old_trades), len(new_trades))
    price_moves = sum(change.price_moves for change in strategies.values())
    price_rate = price_moves / matched if matched else 0.0
    old_money = sum(change.old_money for change in strategies.values())
    new_money = sum(change.new_money for change in strategies.values())
    old_unmatched = sum(change.old_unmatched_money for change in strategies.values())
    new_unmatched = sum(change.new_unmatched_money for change in strategies.values())
    matched_change = sum(change.matched_money_change for change in strategies.values())
    unmatched_limit = UNMATCHED_MONEY_LIMIT * (old_money + new_money)
    matched_limit = MATCHED_MONEY_LIMIT * old_money

    checks = []
    if old_book is not None and new_book is not None:
        checks.extend(_metric_check(f"Book {key}", old_book.get(key), new_book.get(key), limit)
                      for key, limit in BOOK_METRIC_LIMITS.items())
    checks.extend([
        _check("Book trade match", 1.0, match_rate, BOOK_MATCH_MIN, "min match", match_rate < BOOK_MATCH_MIN,
               percent=True),
        _check("Money in unmatched trades", old_unmatched, new_unmatched, unmatched_limit,
               f"max combined ({UNMATCHED_MONEY_LIMIT:.0%} of total absolute PnL)",
               _above(old_unmatched + new_unmatched, unmatched_limit)),
        _check("Prices", 0.0, price_rate, PRICE_MOVE_LIMIT, "max share moving >1 bp",
               _above(price_rate, PRICE_MOVE_LIMIT), percent=True),
        _check("Matched-trade money", 0.0, matched_change, matched_limit,
               f"max absolute PnL change ({MATCHED_MONEY_LIMIT:.0%} of old absolute PnL)",
               _above(matched_change, matched_limit)),
    ])

    strategy_changes = []
    for name, change in strategies.items():
        rate = _match_rate(change.matched, change.old_count, change.new_count)
        unmatched = change.old_unmatched_money + change.new_unmatched_money
        old_sharpe = old_metrics.get(name, {}).get("Sharpe")
        new_sharpe = new_metrics.get(name, {}).get("Sharpe")
        if max(change.old_count, change.new_count) >= STRATEGY_TRADE_MIN:
            checks.extend([
                _check(f"{name} trade match", 1.0, rate, STRATEGY_MATCH_MIN, "min match", rate < STRATEGY_MATCH_MIN,
                       percent=True),
                _metric_check(f"{name} Sharpe", old_sharpe, new_sharpe, STRATEGY_SHARPE_LIMIT),
            ])
        strategy_changes.append({
            "name": name, "old_trades": change.old_count, "new_trades": change.new_count, "match_rate": rate,
            "unmatched_money": unmatched, "matched_money_change": change.matched_money_change,
            "money_change": unmatched + change.matched_money_change,
        })
    strategy_changes.sort(key=lambda row: (-row["money_change"], row["name"]))
    return {
        "status": "fail" if any(check["failed"] for check in checks) else "pass",
        "checks": checks, "old_trades": len(old_trades), "new_trades": len(new_trades),
        "match_rate": match_rate, "quantity_moves": sum(change.quantity_moves for change in strategies.values()),
        "old_sharpe": (old_book or {}).get("Sharpe"), "new_sharpe": (new_book or {}).get("Sharpe"),
        "strategies": strategy_changes,
    }


def _rust_problem() -> str | None:
    try:
        import photon_rust_core
    except ImportError:
        return "the Rust core (photon_rust_core) is not installed; run photontest doctor"
    root = doctor.source_root()
    if root is not None:
        if getattr(photon_rust_core, "SOURCE_DIGEST", None) != doctor.rust_source_digest(root / "rust_core"):
            return "installed Rust core does not match this checkout; run pip install ./rust_core"
    return None


def _compare_case(case, pack_dir, bind, data, rust_problem) -> tuple[dict, dict | None]:
    problem = rust_problem()
    if problem:
        return {"name": case.get("name", "<unnamed>"), "kind": case.get("kind"), "status": "could_not_run",
                "message": problem}, None
    return reference.run_case(case, pack_dir, bind, data)


def _display(value: float | None, *, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4%}" if percent else f"{value:.8g}"


def moved_lines(case: dict) -> list[str]:
    """What moved past a limit, for a failed case."""
    lines = []
    for check in case["checks"]:
        if check["failed"]:
            old, new, limit = (_display(check[key], percent=check["percent"]) for key in ("old", "new", "limit"))
            lines.append(f"{check['name']}: {old} -> {new} (limit {limit}, {check['rule']})")
    lines.append("Most changed strategies: " + ", ".join(
        f"{strategy['name']} ({_display(strategy['money_change'])})" for strategy in case["strategies"][:3]))
    lines.append(f"Quantity moved >1 bp in {case['quantity_moves']} matched trades")
    return lines


def _print_comparison(report: dict) -> None:
    for case in report["cases"]:
        name = case["name"]
        match case["status"]:
            case "pass":
                print(f"PASS {name}: no material change")
                print(f"  trades {case['old_trades']} -> {case['new_trades']}, match {case['match_rate']:.2%}, "
                      f"Sharpe {_display(case['old_sharpe'])} -> {_display(case['new_sharpe'])}, "
                      f"quantity moved >1 bp in {case['quantity_moves']} matched trades")
            case "fail":
                print(f"MOVED {name}")
                print("\n".join(f"  {line}" for line in moved_lines(case)))
            case "not_comparable":
                print(f"NOT_COMPARABLE {name}: {case['message']}")
            case "could_not_run":
                print(f"ERROR {name}: {case['message']}")
    if report.get("message"):
        print(f"ERROR: {report['message']}")


def _replace_file(path: Path, contents: bytes, mode: int) -> None:
    stream = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            stream.write(contents)
        temp_path.chmod(mode)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _accept(pack_path, original, pack, report, results, reason) -> None:
    mode = stat.S_IMODE(pack_path.stat().st_mode)
    created = {**reference._environment(), "date": datetime.date.today().isoformat()}
    pack["created"] = created
    for case, actual in zip(pack["cases"], results):
        case["expected"] = actual
    updated = (json.dumps(pack, indent=1) + "\n").encode("utf-8")
    case_summaries = " | ".join(f"{case['name']!r} {case['new_trades']} trades, Sharpe {_display(case['new_sharpe'])}"
                                for case in report["cases"])
    with pack_path.with_suffix(".accepted.log").open("a", encoding="utf-8") as log:
        _replace_file(pack_path.with_suffix(".previous.json"), original, mode)
        _replace_file(pack_path, updated, mode)
        log.write(f"{created['date']} {created['git_commit'] or 'unknown'} {reason} | {case_summaries}\n")


def run_compare(pack_path: Path, bind: dict[str, str], data: str | None, *, accept: str | None, as_json: bool) -> int:
    """Run comparisons and optionally accept all fresh results as the new baseline."""
    report = {"pack": str(pack_path), "cases": [], "accepted": False}
    try:
        if accept is not None and (not accept.strip() or accept.splitlines() != [accept]):
            raise ValueError("--accept requires a non-blank reason on one line")
        original = pack_path.read_bytes()
        pack = json.loads(original)
        if not isinstance(pack, dict) or pack.get("format") != reference.FORMAT:
            raise ValueError(f"{pack_path} is not a {reference.FORMAT} pack")
        cases = pack.get("cases")
        if not cases:
            raise ValueError("the pack has no cases")
        if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
            raise ValueError("broken pack: invalid cases")
        report.update(name=pack.get("name"), created=pack.get("created"), this_install=reference._environment())
        results = []
        rust_problem = cache(_rust_problem)
        for case in cases:
            comparison, actual = _compare_case(case, pack_path.parent, bind, data, rust_problem)
            report["cases"].append(comparison)
            results.append(actual)
        statuses = {case["status"] for case in report["cases"]}
        status = next((name for name in ("not_comparable", "could_not_run", "fail") if name in statuses), "pass")
        report.update(status=status, exit_code=reference.EXIT[status])
    except (OSError, ValueError) as exc:
        report.update(status="could_not_run", exit_code=reference.EXIT["could_not_run"], message=str(exc))

    if not as_json:
        _print_comparison(report)
    if accept is not None and report["status"] in {"pass", "fail"}:
        try:
            _accept(pack_path, original, pack, report, results, accept.strip())
        except OSError as exc:
            message = f"could not accept the result: {exc}"
            report.update(status="could_not_run", exit_code=reference.EXIT["could_not_run"], message=message)
            if not as_json:
                print(f"ERROR: {message}")
        else:
            report.update(accepted=True, exit_code=0)
    if as_json:
        print(json.dumps(report, indent=2))
    return report["exit_code"]
