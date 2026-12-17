from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
DSL_ARCHIVE_ROOT = ROOT / "docs/dev"
TRACEABILITY_OVERLAY_PATH = DSL_ARCHIVE_ROOT / "DSL_TRACEABILITY_BOOTSTRAP_OWNERSHIP_OVERLAY.md"
PERFORMANCE_BUDGETS_PATH = DSL_ARCHIVE_ROOT / "DSL_PERFORMANCE_BUDGETS.md"
COMPLETION_REPORT_PATH = DSL_ARCHIVE_ROOT / "DSL_PRODUCT_COMPLETION_REPORT.md"
STATUS_VALUES = {
    "Implemented",
    "Ambiguous",
    "Deferred",
    "Rejected",
    "Superseded",
    "Not started",
}
PRIORITY_VALUES = {"MUST", "HIGH", "MED", "LOW"}
TERMINAL_STATUS_VALUES = {"Deferred", "Rejected", "Superseded"}
HIGH_PRIORITY_VALUES = {"MUST", "HIGH"}


@dataclass(frozen=True)
class TraceabilityRow:
    requirement_id: str
    priority: str | None = None
    status: str | None = None
    evidence_summary: str | None = None
    evidence_refs: str | None = None


@dataclass(frozen=True)
class TraceabilitySections:
    definition_ids: frozenset[str]
    reconciliation_ids: frozenset[str]
    ownership_ids: frozenset[str]
    must_high_definition_ids: frozenset[str]


@dataclass(frozen=True)
class BudgetKey:
    expression: str
    bars: int
    symbols: int


def _split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _extract_markdown_table(path: Path, heading: str) -> tuple[list[str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    heading_index = next((index for index, line in enumerate(lines) if line.strip() == heading), None)
    if heading_index is None:
        raise ValueError(f"Could not find heading {heading!r} in {path}")
    heading_level = len(heading) - len(heading.lstrip("#"))

    table_lines: list[str] = []
    header: list[str] | None = None
    in_table = False
    for line in lines[heading_index + 1 :]:
        stripped = line.strip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            if level <= heading_level:
                break
        if stripped.startswith("|"):
            table_lines.append(stripped)
            in_table = True
            continue
        if in_table:
            break
    if len(table_lines) < 2:
        raise ValueError(f"Could not find markdown table under {heading!r} in {path}")

    header = _split_markdown_row(table_lines[0])
    rows: list[dict[str, str]] = []
    for raw_line in table_lines[2:]:
        cells = _split_markdown_row(raw_line)
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells, strict=True)))
    return header, rows


def _extract_markdown_table_any_heading(path: Path, headings: list[str]) -> tuple[list[str], list[dict[str, str]]]:
    last_error: ValueError | None = None
    for heading in headings:
        try:
            return _extract_markdown_table(path, heading)
        except ValueError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError(f"No headings provided for {path}")


def parse_published_budgets(path: Path) -> dict[BudgetKey, dict[str, float]]:
    budgets: dict[BudgetKey, dict[str, float]] = {}
    _header, rows = _extract_markdown_table(path, "## Published budgets")
    for row in rows:
        expression = row["representative expression"].strip("`")
        key = BudgetKey(
            expression=expression,
            bars=int(row["bars"].replace("`", "")),
            symbols=int(row["symbols"].replace("`", "")),
        )
        budgets[key] = {
            "budget_mean_ms": float(row["budget mean"].replace(" ms", "").replace("`", "")),
            "budget_best_ms": float(row["budget best"].replace(" ms", "").replace("`", "")),
        }
    return budgets


def parse_traceability_matrix(path: Path) -> dict[str, TraceabilityRow]:
    _, definition_rows = _extract_markdown_table_any_heading(path, ["## Traceability Matrix", "## Bootstrap Matrix"])
    _, reconciliation_rows = _extract_markdown_table(path, "### Reconciliation Table")
    definition_priority_by_id = {
        row["req_id"]: row["priority"]
        for row in definition_rows
        if row.get("req_id", "").startswith("CP-") and row.get("priority") in PRIORITY_VALUES
    }
    rows: dict[str, TraceabilityRow] = {}
    for row in reconciliation_rows:
        requirement_id = row.get("req_id", "")
        if not requirement_id.startswith("CP-"):
            continue
        status = row.get("current_repo_reality")
        if status not in STATUS_VALUES:
            continue
        rows[requirement_id] = TraceabilityRow(
            requirement_id=requirement_id,
            priority=definition_priority_by_id.get(requirement_id),
            status=status,
            evidence_summary=row.get("evidence_summary"),
            evidence_refs=row.get("evidence_refs"),
        )
    return rows


def parse_traceability_sections(path: Path, overlay_path: Path | None = None) -> TraceabilitySections:
    _, definition_rows = _extract_markdown_table_any_heading(path, ["## Traceability Matrix", "## Bootstrap Matrix"])
    _, reconciliation_rows = _extract_markdown_table(path, "### Reconciliation Table")
    overlay_source = overlay_path or TRACEABILITY_OVERLAY_PATH
    _, ownership_rows = _extract_markdown_table(overlay_source, "## MUST/HIGH Execution Ownership Overlay")

    definition_ids = {
        row["req_id"]
        for row in definition_rows
        if row.get("req_id", "").startswith("CP-") and row.get("priority") in PRIORITY_VALUES
    }
    reconciliation_ids = {
        row["req_id"]
        for row in reconciliation_rows
        if row.get("req_id", "").startswith("CP-") and row.get("current_repo_reality") in STATUS_VALUES
    }
    ownership_ids = {
        row["req_id"]
        for row in ownership_rows
        if row.get("req_id", "").startswith("CP-") and row.get("priority") in PRIORITY_VALUES
    }
    must_high_definition_ids = {
        row["req_id"]
        for row in definition_rows
        if row.get("req_id", "").startswith("CP-") and row.get("priority") in HIGH_PRIORITY_VALUES
    }
    return TraceabilitySections(
        definition_ids=frozenset(definition_ids),
        reconciliation_ids=frozenset(reconciliation_ids),
        ownership_ids=frozenset(ownership_ids),
        must_high_definition_ids=frozenset(must_high_definition_ids),
    )


def compute_status_counts(rows: dict[str, TraceabilityRow]) -> dict[str, int]:
    counts = {"Implemented": 0, "Ambiguous": 0, "Deferred": 0}
    for row in rows.values():
        if row.status in counts:
            counts[row.status] += 1
    return counts


def parse_completion_report_counts(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        r"currently contains `(?P<implemented>\d+)` implemented rows, `(?P<deferred>\d+)` deferred rows, and `(?P<ambiguous>\d+)` ambiguous rows",
        text,
    )
    if match is None:
        raise ValueError(f"Could not find status-count line in {path}")
    return {
        "Implemented": int(match.group("implemented")),
        "Deferred": int(match.group("deferred")),
        "Ambiguous": int(match.group("ambiguous")),
    }


def find_open_high_priority_rows(rows: dict[str, TraceabilityRow]) -> list[str]:
    return sorted(
        requirement_id
        for requirement_id, row in rows.items()
        if row.priority in HIGH_PRIORITY_VALUES and not str(row.status or "").startswith("Implemented")
    )


def find_implemented_rows_without_evidence(rows: dict[str, TraceabilityRow]) -> list[str]:
    missing: list[str] = []
    for requirement_id, row in rows.items():
        if not str(row.status or "").startswith("Implemented"):
            continue
        summary = str(row.evidence_summary or "").strip()
        refs = str(row.evidence_refs or "").strip()
        if not summary or summary in {"-", "—"} or not refs or refs in {"-", "—"}:
            missing.append(requirement_id)
    return sorted(missing)


def find_terminal_state_rows_without_rationale(rows: dict[str, TraceabilityRow]) -> list[str]:
    missing: list[str] = []
    for requirement_id, row in rows.items():
        if row.status not in TERMINAL_STATUS_VALUES:
            continue
        summary = str(row.evidence_summary or "").strip()
        refs = str(row.evidence_refs or "").strip()
        if not summary or summary in {"-", "—"} or not refs or refs in {"-", "—"}:
            missing.append(requirement_id)
    return sorted(missing)


def find_cross_section_coverage_failures(sections: TraceabilitySections) -> list[str]:
    failures: list[str] = []
    if sections.definition_ids != sections.reconciliation_ids:
        missing_from_reconciliation = sorted(sections.definition_ids - sections.reconciliation_ids)
        missing_from_definitions = sorted(sections.reconciliation_ids - sections.definition_ids)
        if missing_from_reconciliation:
            failures.append(
                "requirements missing reconciliation rows: " + ", ".join(missing_from_reconciliation)
            )
        if missing_from_definitions:
            failures.append(
                "reconciliation rows missing requirement definitions: " + ", ".join(missing_from_definitions)
            )
    if sections.must_high_definition_ids != sections.ownership_ids:
        missing_from_ownership = sorted(sections.must_high_definition_ids - sections.ownership_ids)
        missing_from_definitions = sorted(sections.ownership_ids - sections.must_high_definition_ids)
        if missing_from_ownership:
            failures.append(
                "requirements missing ownership rows: " + ", ".join(missing_from_ownership)
            )
        if missing_from_definitions:
            failures.append(
                "ownership rows missing requirement definitions: " + ", ".join(missing_from_definitions)
            )
    return failures


def _iter_measured_budget_results(measured_payload: dict[str, Any]) -> list[tuple[BudgetKey, dict[str, Any]]]:
    if isinstance(measured_payload.get("benchmarks"), list):
        results: list[tuple[BudgetKey, dict[str, Any]]] = []
        for benchmark in measured_payload["benchmarks"]:
            bars = int(benchmark["bars"])
            symbols = int(benchmark["symbols"])
            for result in dict(benchmark.get("results", {})).values():
                key = BudgetKey(expression=str(result["expression"]), bars=bars, symbols=symbols)
                results.append((key, result))
        return results
    if "results" in measured_payload and "bars" in measured_payload and "symbols" in measured_payload:
        bars = int(measured_payload["bars"])
        symbols = int(measured_payload["symbols"])
        return [
            (BudgetKey(expression=str(result["expression"]), bars=bars, symbols=symbols), result)
            for result in dict(measured_payload.get("results", {})).values()
        ]
    raise ValueError("Unsupported performance budget payload shape")


def compare_budget_results(
    published_budgets: dict[BudgetKey, dict[str, float]],
    measured_payload: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    measured_by_key = dict(_iter_measured_budget_results(measured_payload))
    for budget_key, budget in published_budgets.items():
        measured = measured_by_key.get(budget_key)
        if measured is None:
            failures.append(
                f"missing benchmark result for {budget_key.expression} at {budget_key.bars}x{budget_key.symbols}"
            )
            continue
        mean_ms = float(measured["mean_ms"])
        best_ms = float(measured["best_ms"])
        if mean_ms > budget["budget_mean_ms"]:
            failures.append(
                f"{budget_key.expression} at {budget_key.bars}x{budget_key.symbols} mean {mean_ms:.3f} ms exceeds budget {budget['budget_mean_ms']:.3f} ms"
            )
        if best_ms > budget["budget_best_ms"]:
            failures.append(
                f"{budget_key.expression} at {budget_key.bars}x{budget_key.symbols} best {best_ms:.3f} ms exceeds budget {budget['budget_best_ms']:.3f} ms"
            )
    return failures


def run_command(command: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def python_module_is_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def pytest_result_reports_skips(result: dict[str, Any]) -> bool:
    output = f"{result.get('stdout', '')}\n{result.get('stderr', '')}"
    return re.search(r"\b[1-9]\d* skipped\b", output, flags=re.IGNORECASE) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DSL Phase 9 release gate.")
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    parser.add_argument("--skip-budgets", action="store_true")
    parser.add_argument("--skip-ledger-checks", action="store_true")
    args = parser.parse_args()

    summary: dict[str, Any] = {"commands": [], "failures": []}

    if not args.skip_corpus:
        corpus_result = run_command([sys.executable, "scripts/dsl_corpus_gate.py"])
        summary["commands"].append({"name": "corpus_gate", **corpus_result})
        if corpus_result["returncode"] != 0:
            summary["failures"].append("corpus gate failed")

    if not args.skip_drift:
        if not python_module_is_available("pandas_ta"):
            summary["failures"].append("semantic drift dependency missing: pandas_ta is not importable")
        drift_result = run_command([sys.executable, "-m", "pytest", "tests/test_ta_semantic_drift.py", "-q"])
        summary["commands"].append({"name": "semantic_drift", **drift_result})
        if drift_result["returncode"] != 0:
            summary["failures"].append("semantic drift tests failed")
        elif pytest_result_reports_skips(drift_result):
            summary["failures"].append("semantic drift tests were skipped")

    if not args.skip_budgets:
        budget_result = run_command(
            [
                sys.executable,
                "scripts/measure_dsl_surface_budgets.py",
            ]
        )
        summary["commands"].append({"name": "performance_budgets", **budget_result})
        if budget_result["returncode"] != 0:
            summary["failures"].append("performance budget measurement failed")
        else:
            published_budgets = parse_published_budgets(PERFORMANCE_BUDGETS_PATH)
            measured_payload = json.loads(str(budget_result["stdout"]))
            budget_failures = compare_budget_results(published_budgets, measured_payload)
            summary["budget_failures"] = budget_failures
            summary["measured_budget_results"] = measured_payload
            if budget_failures:
                summary["failures"].extend(budget_failures)

    if not args.skip_ledger_checks:
        matrix_path = ROOT / "docs/dev/DSL_SPEC_TRACEABILITY_MATRIX.md"
        traceability_rows = parse_traceability_matrix(matrix_path)
        traceability_sections = parse_traceability_sections(matrix_path, TRACEABILITY_OVERLAY_PATH)
        matrix_counts = compute_status_counts(traceability_rows)
        report_counts = parse_completion_report_counts(COMPLETION_REPORT_PATH)
        open_high_priority_rows = find_open_high_priority_rows(traceability_rows)
        missing_evidence_rows = find_implemented_rows_without_evidence(traceability_rows)
        terminal_state_rows_without_rationale = find_terminal_state_rows_without_rationale(traceability_rows)
        coverage_failures = find_cross_section_coverage_failures(traceability_sections)
        summary["ledger_checks"] = {
            "matrix_counts": matrix_counts,
            "report_counts": report_counts,
            "open_high_priority_rows": open_high_priority_rows,
            "implemented_without_evidence": missing_evidence_rows,
            "terminal_state_rows_without_rationale": terminal_state_rows_without_rationale,
            "coverage_failures": coverage_failures,
        }
        if matrix_counts != report_counts:
            summary["failures"].append(
                f"matrix/report count mismatch: matrix={matrix_counts} report={report_counts}"
            )
        if open_high_priority_rows:
            summary["failures"].append(
                "open MUST/HIGH rows remain: " + ", ".join(open_high_priority_rows)
            )
        if missing_evidence_rows:
            summary["failures"].append(
                "implemented rows without evidence: " + ", ".join(missing_evidence_rows)
            )
        if terminal_state_rows_without_rationale:
            summary["failures"].append(
                "terminal-state rows without rationale: "
                + ", ".join(terminal_state_rows_without_rationale)
            )
        if coverage_failures:
            summary["failures"].extend(coverage_failures)

    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()