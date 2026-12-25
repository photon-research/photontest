"""Pre-execution compatibility audit for RealTest ``.rts`` scripts.

The auditor is a reporting layer over the existing RTS parser/importer. It does
not execute a strategy. Its job is to surface migration classes before a user
gets a silent zero-trade run or a late compiler failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from photontest.config_schema import ConfigNote
from photontest.dsl_field_contract import find_unsupported_runtime_identifiers
from photontest.dsl_special_forms import classify_extern, parse_special_form_expression, special_form_issues
from photontest.expr_ast import BinOp, Compare, CrossAgg, FuncCall, Number, Offset, UnaryOp, ast_to_string, walk
from photontest.expr_parser import ExpressionSyntaxError
from photontest.normalize import normalize_expression
from photontest.realtest_support_registry import get_realtest_support_entry
from photontest.rts_check import script_notes
from photontest.rts_import import (
    RTSStrategy,
    _extract_order_tif_attribute,
    _normalize_data_bar_size,
    _is_section_header,
    _native_parse_refusals,
    _read_block_items,
    _quoted_condition_truth,
    _strip_comments,
    import_rts,
    parse_rts_file,
    rts_setting_policy,
)


COMPATIBILITY_CLASSES: tuple[str, ...] = (
    "first-class",
    "translated",
    "recipe-required",
    "live-rejected",
    "unsupported",
    "unknown",
)

_CLASS_ORDER = {name: idx for idx, name in enumerate(COMPATIBILITY_CLASSES)}
_ALLOWED_TOP_SECTIONS = {
    "data",
    "default",
    "node",
    "offsets",
    "notes",
    "library",
    "parameters",
    "template",
    "strategy",
    "statsgroup",
    "stratdata",
    "combined",
    "settings",
    "testsettings",
    "testscan",
    "scansettings",
    "ordersettings",
    "testdata",
    "charts",
    "import",
    "datavaluefile",
    "eventlist",
    "eventlists",
    "results",
    "trades",
    "graphs",
    "optimize",
    "optimizesettings",
    "scan",
    "tradelist",
    "benchmark",
    "pyramiding",
    "orders",
    "sessions",
}
_EXPR_FIELDS = {
    "EntrySetup": "entry_setup",
    "ExitRule": "exit_rule",
    "DailySetup": "daily_setup",
    "EntryLimit": "entry_limit",
    "EntryStop": "entry_stop",
    "ExitLimit": "exit_limit",
    "ExitStop": "exit_stop",
    "LimitExtra": "limit_extra",
    "SetupScore": "setup_score",
    "SetupSkip": "setup_skip",
    "Slippage": "slippage",
    "Quantity": "quantity_expr",
}
_ORDER_TIF_FIELDS = frozenset({"EntryLimit", "EntryStop", "ExitLimit", "ExitStop"})
_TOP_SECTION = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*(.*?)\s*$")
_SHARES_ZERO_GATE = re.compile(r"\bShares\s*(?:=|==)\s*0\b", re.I)
_EXTERN_GROUP_CALL = re.compile(r"Extern\s*\(\s*@", re.I)
_EXTERN_GROUP_STRATDATA = re.compile(r"Extern\s*\(\s*@\w+\s*,\s*(\w+)\s*(?:\[\s*\d+\s*\])?\s*\)", re.I)
_AVAILABLE_BAR_REWRITE = re.compile(
    r"\b(?:MA|Highest|Lowest)\s*\([^)]*\bMIN\s*\(\s*BarNum\s*,",
    re.I,
)
_OHLC_ALIAS = re.compile(r"\b(Open|High|Low|Close|Volume)\b", re.I)
_REF_CALL = re.compile(r"\bRef\s*\(", re.I)
_RANK_EXTRA = re.compile(r"#rank\s+Extra\b", re.I)
_MARKET_CAP_RANK = re.compile(r"\bMarketCapRank\b", re.I)
_EXTERNAL_FIELD = re.compile(r'\bExternal\s*\(\s*["\']([^"\']+)["\']\s*\)', re.I)
_PYRAMIDING_FIELDS = {
    "allowpyramid",
    "maxpyramid",
    "pyramid",
    "pyramiding",
}
_MULTI_CURRENCY_FIELDS = {
    "accountcurrency",
    "basecurrency",
    "currency",
    "datacurrency",
    "fxrate",
    "fxrates",
}
_THREE_PHASE_BAR_FIELDS = {
    "barprocessing",
    "barmode",
    "entryphase",
    "exitphase",
    "pricephase",
    "signalphase",
    "updatephase",
}
_TOP_SECTION_FINDING_IDS = {
    "orders": "orders_source_import",
    "datavalue": "data_value_file",
    "customoutput": "custom_output_formula",
    "events": "event_import",
    "event": "event_import",
    "optimizer": "optimizer_parameters",
    "optimize": "optimize_settings",
    "scan": "scan_workflow",
    "tradelist": "trade_list",
    "trades": "trade_list",
    "benchmark": "benchmark_strategy",
    "ordersettings": "order_generation_settings",
    "ordergeneration": "order_generation_settings",
}
_ARTIFACT_WORKFLOW_SECTIONS = {"charts", "testdata"}
_STRATEGY_GAP_FINDING_IDS = {
    "customoutput": "custom_output_formula",
    "customoutputformula": "custom_output_formula",
    "outputformula": "custom_output_formula",
}

_FINDING_POINTERS: dict[str, str] = {
    "maxexposure": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L9 Dynamic caps / MaxExposure); docs/guides/REGIME_THROTTLE_RECIPE.md"
    ),
    "openslip": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L8 Per-order-type slippage)"
    ),
    "closeslip": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L8 Per-order-type slippage)"
    ),
    "limitslip": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L8 Per-order-type slippage)"
    ),
    "stopslip": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L8 Per-order-type slippage)"
    ),
    "allocation": (
        "docs/specs/PRACTITIONER_IMPROVEMENT_SPEC_2026-08-08.md "
        "(L10 dynamic Allocation)"
    ),
    "volrank name collision": "docs/reference/DSL_REFERENCE.md (VolRank name collision)",
    "strategym2m": "docs/reference/dsl/DSL_FIELD_CONTEXT_MATRIX.md (entry_setup legality)",
    "customoutput": "docs/PHOTONTEST_AND_REALTEST.md (output-only items)",
    "custom output": "docs/PHOTONTEST_AND_REALTEST.md (output-only items)",
    "eventlist": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (EventList Migration)",
    "event_import": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (EventList Migration)",
    "events": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (EventList Migration)",
    "pyramiding": "docs/guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md (pyramiding)",
    "daysheld": "docs/guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md (time stops)",
    "datavaluefile": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (PIT data)",
    "data_value": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (PIT data)",
    "optimize": "docs/reference/OPTIMIZATION_RESUME.md",
    "scan": "docs/reference/RESEARCH_SCAN.md",
    "extern": "docs/reference/DSL_REFERENCE.md (Extern)",
    "orders": "docs/guides/migration/DSL_REALTEST_MIGRATION_EXAMPLES.md (orders)",
}


@dataclass(frozen=True)
class AuditFinding:
    compatibility_class: str
    path: str
    construct: str
    message: str
    evidence: str = ""
    suggested_alternative: str = ""
    code: str = ""
    source_span: dict[str, int | str] | None = None
    status: str = ""
    replacement_or_recipe: str = ""
    finding_id: str = ""

    def __post_init__(self) -> None:
        if self.compatibility_class not in _CLASS_ORDER:
            raise ValueError(f"unknown compatibility class: {self.compatibility_class}")
        if not self.code:
            slug = re.sub(r"[^a-z0-9]+", "_", self.construct.lower()).strip("_") or "construct"
            object.__setattr__(self, "code", f"RT.{slug}.{self.compatibility_class.replace('-', '_')}")
        if self.source_span is None:
            match = re.search(r"\bline\s+(\d+)\b", self.path, re.I)
            if match:
                line = int(match.group(1))
                object.__setattr__(self, "source_span", {"start_line": line, "end_line": line})
        if not self.status:
            object.__setattr__(self, "status", self.compatibility_class)
        if not self.replacement_or_recipe:
            object.__setattr__(self, "replacement_or_recipe", self.suggested_alternative)

    def with_identity(self) -> "AuditFinding":
        payload = {
            "compatibility_class": self.compatibility_class,
            "path": self.path,
            "construct": self.construct,
            "message": self.message,
            "evidence": self.evidence,
            "source_span": self.source_span,
            "replacement_or_recipe": self.replacement_or_recipe,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:20]
        return replace(self, finding_id=f"RTF-{digest}")


@dataclass(frozen=True)
class RTSAuditReport:
    source_path: str
    summary: dict[str, int]
    findings: list[AuditFinding]
    import_notes: list[ConfigNote]
    source_sha256: str = ""
    report_sha256: str = ""
    diagnostic_receipt: dict[str, Any] = field(default_factory=dict)

    @property
    def has_unsupported(self) -> bool:
        return self.summary.get("unsupported", 0) > 0

    def to_dict(self) -> dict[str, Any]:
        from photontest.realtest_workflow_inventory import workflow_inventory

        return {
            "source_path": self.source_path,
            "summary": dict(self.summary),
            "findings": [asdict(f) for f in self.findings],
            "import_notes": [asdict(n) for n in self.import_notes],
            "source_sha256": self.source_sha256,
            "report_sha256": self.report_sha256,
            "diagnostic_receipt": dict(self.diagnostic_receipt),
            "workflow_inventory": workflow_inventory(),
        }


def _build_diagnostic_receipt(
    *,
    text: str,
    script: Any | None,
    findings: list[AuditFinding],
    notes: list[ConfigNote],
) -> dict[str, Any]:
    """Summarize importer stages without conflating parsing with execution support."""
    nonblank_lines = sum(1 for line in text.splitlines() if line.strip())
    strategies = list(getattr(script, "strategies", ()) or ())
    support_classes = dict(
        getattr(getattr(script, "source_model", None), "support_classes", {}) or {}
    )
    translated = [
        finding.finding_id
        for finding in findings
        if finding.compatibility_class == "translated"
    ]
    external = [
        finding.finding_id
        for finding in findings
        if any(
            token in " ".join(
                [finding.path, finding.construct, finding.message, finding.evidence]
            ).lower()
            for token in ("extern", "external", "datafile", "eventlist", "syminfo")
        )
    ]
    refused_classes = {"recipe-required", "live-rejected", "unsupported", "unknown"}
    refusals = [
        asdict(finding)
        for finding in findings
        if finding.compatibility_class in refused_classes
    ]
    error_notes = [asdict(note) for note in notes if note.level == "error"]
    return {
        "schema": "photontest.realtest-import-diagnostic.v1",
        "parse_retention": {
            "source_nonblank_lines": nonblank_lines,
            "script_parsed": script is not None,
            "strategies_retained": len(strategies),
            "strategy_fields_retained": sum(
                len(getattr(strategy, "fields", {}) or {}) for strategy in strategies
            ),
            "data_items_retained": len(getattr(script, "data_items", ()) or ()),
            "library_items_retained": len(getattr(script, "library", {}) or {}),
        },
        "capability": {
            "source_sections": support_classes,
            "finding_counts": dict(
                sorted(
                    {
                        name: sum(
                            finding.compatibility_class == name for finding in findings
                        )
                        for name in COMPATIBILITY_CLASSES
                    }.items()
                )
            ),
        },
        "normalization": {
            "applied": script is not None,
            "scope": "imported strategy expressions only",
            "note": "normalization does not imply executable support",
        },
        "lowering": {"translated_finding_ids": translated},
        "external_dependencies": {"finding_ids": external},
        "refusals": {"findings": refusals, "import_errors": error_notes},
    }


def audit_rts_file(
    path: str | Path,
    *,
    mode: str = "test",
) -> RTSAuditReport:
    """Audit a RealTest script and return compatibility-class findings."""
    p = Path(path)
    text = _read_source_text(p)
    findings: list[AuditFinding] = []
    notes: list[ConfigNote] = []

    script = None
    try:
        script = parse_rts_file(p, mode=mode)
        text = script.effective_source
        findings.extend(_find_unknown_sections(text))
        config, notes = import_rts(p, mode=mode, _script=script)
        notes = [*notes, *script_notes(config)]
    except Exception as exc:  # noqa: BLE001 - audit must report conversion errors
        findings.append(
            AuditFinding(
                "unsupported",
                str(p),
                "RTS import",
                "Script could not be imported into the Photon portfolio schema before execution.",
                f"{type(exc).__name__}: {exc}",
            )
        )

    if script is not None:
        findings.extend(_classify_source_model(script.source_model, notes, benchmark_names=[
            strategy.name for strategy in script.strategies if strategy.is_benchmark and strategy.name
        ]))
        findings.extend(_classify_data_and_library(script.data.items(), "data"))
        findings.extend(_classify_data_and_library(script.library.items(), "library"))
        source_timeframe = None
        try:
            source_timeframe = _normalize_data_bar_size(
                script.source_model.import_settings.bar_size
                or script.source_model.execution_settings.bar_size
                or "Daily"
            )
        except ValueError:
            pass  # The importer already reports an invalid authored source clock.
        for strategy in script.strategies:
            findings.extend(_classify_strategy(strategy, source_timeframe=source_timeframe,
                                               strat_data_names=script.source_model.strat_data))
        findings.extend(_classify_additions(script))

    findings.extend(_classify_import_notes(
        notes, strat_data_names=script.source_model.strat_data if script is not None else ()))
    # A field is first-class only when nothing else was found for it; the importer's notes (an unknown
    # function, say) arrive after the per-field pass, so drop the generic line where they flag the field.
    flagged = {finding.path for finding in findings if finding.compatibility_class != "first-class"}
    findings = [finding for finding in findings
                if not (finding.message == _FIELD_FIRST_CLASS_MESSAGE and finding.path in flagged)]
    findings = _attach_source_spans(_dedupe_and_sort(findings), text)
    if script is not None and any(origin != str(p.resolve()) for origin, _ in script.source_origins):
        located = []
        for finding in findings:
            span = finding.source_span
            if span is not None:
                offset = int(span["start_line"]) - 1
                if 0 <= offset < len(script.source_origins):
                    origin, line = script.source_origins[offset]
                    span = {**span, "source_path": origin, "start_line": line, "end_line": line}
                    finding = replace(finding, source_span=span)
            located.append(finding)
        findings = located
    findings = [finding.with_identity() for finding in findings]
    summary = {name: 0 for name in COMPATIBILITY_CLASSES}
    for finding in findings:
        summary[finding.compatibility_class] += 1
    source_sha256 = (script.source_sha256 if script is not None else
                     hashlib.sha256(_canonical_source(text).encode("utf-8")).hexdigest())
    report_payload = {
        "source_sha256": source_sha256,
        "summary": summary,
        "findings": [asdict(finding) for finding in findings],
    }
    diagnostic_receipt = _build_diagnostic_receipt(
        text=text,
        script=script,
        findings=findings,
        notes=notes,
    )
    report_payload["diagnostic_receipt"] = diagnostic_receipt
    report_sha256 = hashlib.sha256(
        json.dumps(report_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return RTSAuditReport(
        source_path=str(p),
        summary=summary,
        findings=findings,
        import_notes=notes,
        source_sha256=source_sha256,
        report_sha256=report_sha256,
        diagnostic_receipt=diagnostic_receipt,
    )


def format_text_report(report: RTSAuditReport) -> str:
    receipt = report.diagnostic_receipt
    retention = dict(receipt.get("parse_retention") or {})
    refusals = dict(receipt.get("refusals") or {})
    lines = [
        "RealTest compatibility audit",
        f"Source: {report.source_path}",
        "Import diagnostic:",
        f"  parsed: {bool(retention.get('script_parsed'))}",
        f"  strategies retained: {int(retention.get('strategies_retained', 0))}",
        f"  strategy fields retained: {int(retention.get('strategy_fields_retained', 0))}",
        f"  refusals: {len(refusals.get('findings') or []) + len(refusals.get('import_errors') or [])}",
        "Summary:",
    ]
    for name in COMPATIBILITY_CLASSES:
        lines.append(f"  {name}: {report.summary.get(name, 0)}")
    if report.findings:
        lines.append("Findings:")
        for finding in report.findings:
            lines.append(
                f"  [{finding.compatibility_class}] {finding.path}: "
                f"{finding.construct} - {finding.message}"
            )
            if finding.evidence:
                lines.append(f"    evidence: {finding.evidence}")
            if (
                finding.compatibility_class
                in {"recipe-required", "live-rejected", "unsupported"}
                and finding.replacement_or_recipe
            ):
                lines.append(f"    pointer: {finding.replacement_or_recipe}")
    else:
        lines.append("Findings: none")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest rt-audit",
        description="Audit a RealTest .rts script before running or migrating it.",
    )
    parser.add_argument("script", help="Path to a RealTest .rts script")
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON"
    )
    parser.add_argument(
        "--allow-unsupported",
        action="store_true",
        help="return 0 even when unsupported constructs are found",
    )
    args = parser.parse_args(argv)

    report = audit_rts_file(args.script)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(format_text_report(report), end="")
    return 2 if report.has_unsupported and not args.allow_unsupported else 0


def _canonical_source(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_source_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return _canonical_source(raw.decode(encoding))
        except UnicodeDecodeError:
            continue
    raise ValueError("RTS source is not valid UTF-8 or Windows-1252 text")


def _strip_inline_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for idx, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote is not None:
            escaped = True
            continue
        if char in {'"', "'"}:
            quote = None if quote == char else char if quote is None else quote
            continue
        if char == "/" and idx + 1 < len(line) and line[idx + 1] == "/" and quote is None:
            return line[:idx].rstrip()
    return line.rstrip("\n")


def _find_unknown_sections(text: str) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    artifact_workflow_section: str | None = None
    singleton_seen: dict[str, int] = {}
    repeatable = {"notes", "strategy", "benchmark", "template", "statsgroup", "datavaluefile", "eventlist",
                  "settings", "testsettings", "scansettings", "optimizesettings", "ordersettings",
                  "data", "library", "parameters"}
    current_section: str | None = None
    lines = _strip_comments(text).splitlines()
    body_end = 0
    for lineno, raw_line in enumerate(lines, start=1):
        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue
        is_header = _is_section_header(line, section=current_section)
        match = _TOP_SECTION.match(line)
        if not match:
            continue
        section = match.group(1)
        section_key = section.lower()
        if (not is_header and lineno <= body_end and artifact_workflow_section is None
                and (line[:1].isspace() or section_key not in _TOP_SECTION_FINDING_IDS)):
            continue
        if is_header and section_key in _ALLOWED_TOP_SECTIONS:
            current_section = section_key
            _, body_end = _read_block_items(lines, lineno, section=section_key)
            if section_key not in repeatable and section_key in singleton_seen:
                findings.append(
                    AuditFinding(
                        "unknown",
                        f"line {lineno}",
                        section,
                        "Duplicate singleton RTS section has ambiguous merge semantics.",
                        _evidence(
                            "duplicate_section",
                            {"first_line": singleton_seen[section_key], "duplicate_line": lineno},
                        ),
                    )
                )
            singleton_seen.setdefault(section_key, lineno)
            artifact_workflow_section = (
                section_key if section_key in _ARTIFACT_WORKFLOW_SECTIONS else None
            )
            continue
        if artifact_workflow_section is not None:
            if artifact_workflow_section == "testdata":
                # Importer checks trading dependencies, including transitive ones.
                continue
            findings.append(
                AuditFinding(
                    "translated",
                    f"line {lineno}",
                    section,
                    (
                        "RealTest Charts workflow expression is preserved as "
                        "artifact metadata and ignored for Photon execution."
                    ),
                    _evidence(
                        "artifact_workflow_only",
                        {
                            "section": artifact_workflow_section,
                            "field": section,
                            "bucket": "artifact_workflow_only",
                        },
                    ),
                )
            )
            continue
        message = "Unsupported RealTest section; audit this before execution."
        finding_id = _TOP_SECTION_FINDING_IDS.get(section_key)
        findings.append(
            AuditFinding(
                "unsupported",
                f"line {lineno}",
                section,
                message,
                _evidence(finding_id, line.strip()),
            )
        )
    return findings


def _evidence(finding_id: str | None, detail: object) -> str:
    text = str(detail or "").strip()
    if not finding_id:
        return text
    return f"finding_id={finding_id}; {text}" if text else f"finding_id={finding_id}"


def _has_tradelist_metadata(settings: Mapping[str, object]) -> bool:
    if not settings:
        return False
    return any(
        settings.get(key) not in (None, "", {}, [], False)
        for key in (
            "raw_fields",
            "tl_fields",
            "tl_adjusted",
            "tl_time_shift",
            "tl_strat_name",
            "tl_end_date",
        )
    ) or settings.get("input_kind") not in (None, "", "unknown")


def _classify_source_model(source_model: Any, notes: Sequence[ConfigNote] = (), *, benchmark_names: Sequence[str] = ()) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    source = source_model.to_dict() if hasattr(source_model, "to_dict") else {}
    import_settings = dict(source.get("import_settings") or {})
    data_value_files = list(source.get("data_value_files") or [])
    event_lists = list(source.get("event_lists") or [])
    order_settings = dict(source.get("order_settings") or {})
    execution_settings = dict(source.get("execution_settings") or {})
    optimization = dict(source.get("optimization") or {})
    workflows = dict(source.get("workflows") or {})
    support_classes = dict(source.get("support_classes") or {})
    for idx, recipe in enumerate(source.get("import_sources") or []):
        for key, value in recipe.items():
            if str(key).casefold() in {"syminfo", "syminfofile", "eventlistfile"}:
                findings.append(AuditFinding(
                    "recipe-required", f"_portfolio.import_sources[{idx}].{key}", key,
                    "Supplied stock data has bounded numeric bindings. "
                    "Unsupported missing/string/timing/economic forms still refuse.",
                    _evidence("stock_data_bindings", value),
                ))
    if "Import" in support_classes or any(
        v not in (None, "", False) for v in import_settings.values()
    ):
        mapped = next((note.message for note in notes if note.level == "info"
                       and note.path == "_portfolio.import.CSVFile" and note.message.startswith("Using local source")),
                      None)
        findings.append(
            AuditFinding(
                "translated" if mapped else "recipe-required",
                "_portfolio.import",
                "Import",
                mapped or "RealTest Import settings are preserved as typed metadata; source-data execution semantics require an explicit mapping.",
                _evidence("import_settings", {"status": "mapped-local-csv" if mapped else "preserved-metadata",
                                              **import_settings}),
            )
        )
    raw_execution_settings = dict(execution_settings.get("raw_fields") or {})
    for key, value in raw_execution_settings.items():
        outcome, reason = rts_setting_policy(key)
        path = f"_portfolio.settings.{key}"
        key_notes = [note for note in notes if note.path.casefold() in {
            path.casefold(), f"_portfolio.{key}".casefold(),
        }]
        errors = [note for note in key_notes if note.level == "error"]
        if errors:
            outcome, reason = "error", "; ".join(note.message for note in errors)
        elif key_notes:
            reason = key_notes[-1].message
        findings.append(
            AuditFinding(
                {"applied": "first-class", "ignored": "translated", "error": "unsupported"}[outcome],
                path, key,
                f"RealTest Settings.{key}: {'refused' if outcome == 'error' else outcome}; {reason}",
                _evidence("settings_policy", {"outcome": outcome, "value": value}),
            )
        )
    for idx, spec in enumerate(data_value_files):
        findings.append(
            AuditFinding(
                "recipe-required",
                f"_portfolio.data_value_files[{idx}]",
                "DataValueFile",
                "RealTest DataValueFile is preserved as typed metadata; PIT/as-of execution is not executable by this audit.",
                _evidence("data_value_file", {"status": "preserved-metadata", **dict(spec)}),
            )
        )
    for idx, spec in enumerate(event_lists):
        findings.append(
            AuditFinding(
                "recipe-required",
                f"_portfolio.event_lists[{idx}]",
                "EventList",
                "RealTest EventList is preserved as typed metadata; event execution semantics remain recipe-required.",
                _evidence("event_import", {"status": "preserved-metadata", **dict(spec)}),
            )
        )
    optimize_parameters = dict(optimization.get("parameters") or {})
    optimize_settings = dict(optimization.get("optimize_settings") or {})
    if optimize_parameters:
        findings.append(
            AuditFinding(
                "recipe-required",
                "_portfolio.optimize",
                "Optimize",
                "RealTest optimize parameters are preserved as workflow metadata; exact optimizer semantics remain recipe-required.",
                _evidence("optimize_settings", optimize_parameters),
            )
        )
    if optimize_settings:
        findings.append(
            AuditFinding(
                "recipe-required",
                "_portfolio.optimize_settings",
                "OptimizeSettings",
                "RealTest optimize settings are preserved as workflow metadata; exact optimizer semantics remain recipe-required.",
                _evidence("optimize_settings", optimize_settings),
            )
        )
    scan_fields = dict(workflows.get("scan_fields") or {})
    if scan_fields:
        findings.append(
            AuditFinding(
                "recipe-required",
                "_portfolio.scan",
                "Scan",
                "RealTest Scan workflow fields are preserved as metadata; scanner execution is not source parity.",
                _evidence("scan_workflow", scan_fields),
            )
        )
    trade_list_fields = dict(workflows.get("trade_list_fields") or {})
    trade_list_settings = dict(workflows.get("trade_list") or {})
    trade_list_evidence: dict[str, object] = dict(trade_list_fields)
    if _has_tradelist_metadata(trade_list_settings):
        trade_list_evidence["settings"] = trade_list_settings
    if trade_list_evidence:
        findings.append(
            AuditFinding(
                "recipe-required",
                "_portfolio.tradelist",
                "TradeList",
                (
                    "RealTest TradeList fields are preserved for read-only playback/import review; "
                    "TLAdjusted, TLTimeShift, TLStratName, and TLEndDate remain provenance/metadata "
                    "unless a dedicated artifact workflow applies them explicitly."
                ),
                _evidence("trade_list", trade_list_evidence),
            )
        )
    benchmark_strategies = list(workflows.get("benchmark_strategies") or [])
    if benchmark_strategies:
        findings.append(
            AuditFinding(
                "translated" if benchmark_names else "unsupported",
                "_portfolio.benchmark",
                "Benchmark",
                "Named Benchmark definitions use isolated strategy analytics; unsupported elements are import errors. "
                if benchmark_names else
                "Benchmark requires a named definition with trading rules; Strategy references are unsupported.",
                _evidence("benchmark_strategy", benchmark_strategies),
            )
        )
    has_orders_source = "Orders" in support_classes or any(
        v not in (None, "", False) for v in order_settings.values()
    )
    if not has_orders_source:
        return findings
    orders_entry = get_realtest_support_entry("orders")
    mode = str(order_settings.get("orders_mode") or "").strip().lower()
    live_data = bool(order_settings.get("orders_live_data"))
    evidence = _evidence("orders_source_import", order_settings)
    if live_data or mode in {"broker", "brokersubmit", "submit", "live", "orderclerk"}:
        findings.append(
            AuditFinding(
                "unsupported",
                "_portfolio.orders",
                "Orders",
                (
                    "RealTest Orders source contains broker/live settings and cannot be imported "
                    f"by the dry-run order-sheet path. Support mode: {orders_entry.mode}; "
                    f"live status: {orders_entry.live_status}."
                ),
                evidence,
            )
        )
        return findings
    findings.append(
        AuditFinding(
            "recipe-required",
            "_portfolio.orders",
            "Orders",
            (
                "RealTest Orders source can be preserved as a dry-run order sheet artifact; "
                f"it does not submit broker orders. Support mode: {orders_entry.mode}."
            ),
            evidence,
        )
    )
    return findings


def _classify_data_and_library(
    items: Iterable[tuple[str, str]], section: str
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for key, value in items:
        path = f"_portfolio.{section}.{key}"
        expr = str(value or "")
        if (
            _RANK_EXTRA.search(expr)
            or _MARKET_CAP_RANK.search(key)
            or _MARKET_CAP_RANK.search(expr)
        ):
            findings.append(
                AuditFinding(
                    "recipe-required",
                    path,
                    key,
                    "Full-universe rank semantics require a documented data-block or precomputed-matrix recipe.",
                    expr,
                )
            )
        findings.extend(_classify_extern(path, expr))
        if not findings or not any(f.path == path for f in findings):
            findings.append(
                AuditFinding(
                    "first-class",
                    path,
                    key,
                    "Library/data expression has a direct Photon import path.",
                    expr,
                )
            )
    return findings


_FIELD_FIRST_CLASS_MESSAGE = "Expression imports on the public Photon DSL path."


def _classify_strategy(strategy: RTSStrategy, *, source_timeframe: str | None = None,
                       strat_data_names: Iterable[str] = ()) -> list[AuditFinding]:
    findings: list[AuditFinding] = [
        AuditFinding(
            "first-class",
            strategy.name,
            "Strategy",
            "Strategy block imports into a Photon strategy config.",
            strategy.name,
        )
    ]
    for source_field, photon_field in _EXPR_FIELDS.items():
        raw = strategy.fields.get(source_field)
        if raw is None or str(raw).strip() == "":
            continue
        raw_expr = str(raw).strip()
        if source_field == "Quantity" and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)", raw_expr):
            continue  # A numeric Quantity (including RealTest's trailing-dot "1.") is not a formula.
        if source_field in {"EntrySetup", "ExitRule"}:
            quoted_truth = _quoted_condition_truth(raw_expr)
            if quoted_truth is not None:
                raw_expr = quoted_truth
        path = f"{strategy.name}.{photon_field}"
        if source_field in _ORDER_TIF_FIELDS:
            expression_text, _tif, tif_error = _extract_order_tif_attribute(
                raw_expr, field_name=source_field
            )
            if tif_error is None:
                raw_expr = expression_text
            else:
                # Keep the authored text so malformed/unsupported attributes
                # remain visible to the ordinary syntax audit.  The dedicated
                # finding preserves the importer-level TIF diagnostic too.
                findings.append(
                    AuditFinding(
                        "unsupported",
                        path,
                        "Order TIF",
                        tif_error,
                        raw_expr,
                    )
                )
        findings.extend(_classify_translations(path, source_field, raw_expr))
        findings.extend(_classify_special_forms(path, photon_field, raw_expr, source_timeframe=source_timeframe,
                                                strat_data_names=strat_data_names))
        findings.extend(
            _classify_runtime_identifier_legality(path, photon_field, raw_expr)
        )
        if not any(f.path == path for f in findings):
            findings.append(
                AuditFinding(
                    "first-class",
                    path,
                    source_field,
                    _FIELD_FIRST_CLASS_MESSAGE,
                    raw_expr,
                )
            )
    findings.extend(_classify_strategy_gap_fields(strategy))
    return findings


def _classify_additions(script: Any) -> list[AuditFinding]:
    """PhotonTest additions (``rts_additions``): shorthand is translated, an engine addition runs first-class."""
    from photontest.rts_additions import addition_spans
    from photontest.rts_check import SourceIndex

    index = SourceIndex(script)
    return [
        AuditFinding(
            # Prices: and MinOrder: need the dataset catalog binding, which a frozen fixture (trade bars only) cannot
            # supply.
            "translated" if row.lowering == "shorthand"
            else "recipe-required" if row.name in ("Prices", "MinOrder") else "first-class",
            f"line {start + 1}",
            row.name,
            f"PhotonTest addition, not RealTest: {row.summary}",
            index.lines[start].strip(),
        )
        for row, spans in addition_spans(script, index) for start, _ in spans
    ]


def _classify_translations(
    path: str, source_field: str, raw_expr: str
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    if source_field == "EntrySetup" and _SHARES_ZERO_GATE.search(raw_expr):
        findings.append(
            AuditFinding(
                "translated",
                path,
                "Shares = 0",
                "RealTest flat-position entry guard is stripped during import; allocation state handles position availability.",
                raw_expr,
            )
        )
    if _AVAILABLE_BAR_REWRITE.search(raw_expr):
        findings.append(
            AuditFinding(
                "translated",
                path,
                "available-bars lookback",
                "RealTest MIN(BarNum, n) available-bars pattern is importer-translated to a canonical Photon helper.",
                raw_expr,
            )
        )
    if _OHLC_ALIAS.search(raw_expr):
        findings.append(
            AuditFinding(
                "translated",
                path,
                "OHLCV aliases",
                "RealTest-style OHLCV aliases are normalized to canonical Photon symbols.",
                raw_expr,
            )
        )
    if _REF_CALL.search(raw_expr):
        if source_field == "ExitRule":
            compatibility_class = "first-class"
            message = (
                "Bounded historical Ref() lookback is supported in the audited "
                "exit-rule fallback context."
            )
        else:
            compatibility_class = "recipe-required"
            message = (
                "Ref() is not first-class in this field; use an ordinary series[n] "
                "lookback or a precomputed matrix."
            )
        findings.append(
            AuditFinding(
                compatibility_class,
                path,
                "Ref(series, n)",
                message,
                _evidence("broad_ref", raw_expr),
            )
        )
    if any(identifier.casefold() == "daysheld" for identifier in _native_parse_refusals(raw_expr)):
        findings.append(
            AuditFinding(
                "unsupported",
                path,
                "DaysHeld",
                "parse error: DaysHeld is an unrecognized syntax element; imported RTS refuses it. Use BarsHeld.",
                _evidence("daysheld_time_stop", raw_expr),
            )
        )
    return findings


def _classify_strategy_gap_fields(strategy: RTSStrategy) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for key, value in strategy.fields.items():
        normalized = key.lower()
        path = f"{strategy.name}.{key}"
        evidence = f"{key}: {value}"
        if normalized in _PYRAMIDING_FIELDS:
            findings.append(
                AuditFinding(
                    "recipe-required",
                    path,
                    "Pyramiding",
                    "RealTest add-to-existing-position semantics remain a visible parity gap and need a dedicated migration recipe or implementation before execution.",
                    _evidence("pyramiding", evidence),
                )
            )
        elif normalized in _MULTI_CURRENCY_FIELDS:
            findings.append(
                AuditFinding(
                    "recipe-required",
                    path,
                    "multi-currency",
                    "Multi-currency cash/FX accounting is not promoted as full RealTest parity; review currency assumptions before execution.",
                    _evidence("multi_currency", evidence),
                )
            )
        elif normalized in _THREE_PHASE_BAR_FIELDS:
            findings.append(
                AuditFinding(
                    "recipe-required",
                    path,
                    "three-phase bar processing",
                    "RealTest-style open/intraday/close bar-phase processing needs explicit timing review before migration.",
                    evidence,
                )
            )
        elif normalized in _STRATEGY_GAP_FINDING_IDS:
            findings.append(
                AuditFinding(
                    "recipe-required",
                    path,
                    "custom output formula",
                    "RealTest custom output formulas are reporting/workflow state and need an explicit migration target before execution.",
                    _evidence(_STRATEGY_GAP_FINDING_IDS[normalized], evidence),
                )
            )
    return findings


def _classify_extern(path: str, raw_expr: str) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for match in _EXTERNAL_FIELD.finditer(raw_expr):
        findings.append(
            AuditFinding(
                "first-class",
                path,
                'External("field")',
                "Named external data fields map to columns supplied by the resolved input manifest.",
                _evidence("external_data_field", match.group(1)),
            )
        )
    try:
        ast = parse_special_form_expression(raw_expr)
    except ExpressionSyntaxError:
        return findings  # The special-form/normal expression check owns syntax errors.
    for node in walk(ast):
        if not isinstance(node, FuncCall) or node.name.lower() != "extern":
            continue
        form = classify_extern(node)
        if form.error:
            findings.append(AuditFinding("unsupported", path, "Extern", form.error, raw_expr))
        elif form.kind == "library_symbol":
            findings.append(AuditFinding(
                "first-class", path, "Extern(SYMBOL, expr)",
                "Cross-symbol Extern() maps to the public symbol-broadcast evaluation contract.", raw_expr,
            ))
        elif form.kind == "strategy_gate":
            findings.append(AuditFinding(
                "first-class", path, "Extern(@strategy, Shares = 0)",
                "Bounded cross-strategy flat-position gate has an executable Photon path.", raw_expr,
            ))
    return findings


def _classify_special_forms(
    path: str,
    photon_field: str,
    raw_expr: str,
    *, source_timeframe: str | None = None, strat_data_names: Iterable[str] = (),
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for match in _EXTERNAL_FIELD.finditer(raw_expr):
        findings.append(
            AuditFinding(
                "first-class",
                path,
                'External("field")',
                "Named external data fields map to columns supplied by the resolved input manifest.",
                _evidence("external_data_field", match.group(1)),
            )
        )
    try:
        normalized = normalize_expression(
            raw_expr, source="realtest", resolve_functions=True
        )
        issues = special_form_issues(
            normalized, photon_field, source_timeframe=source_timeframe, prepared_externs=True,
            strat_data_names=strat_data_names,
        )
    except (ExpressionSyntaxError, SyntaxError, ValueError) as exc:
        return findings + [
            AuditFinding(
                "unsupported",
                path,
                "DSL parse",
                "Expression could not be checked against the executable special-form contract.",
                f"{type(exc).__name__}: {exc}",
            )
        ]
    findings.extend(
        AuditFinding(
            "unsupported",
            path,
            issue.form,
            issue.message,
            (
                _evidence("runtime_extern_state", raw_expr)
                if issue.form == "Extern" and "@" in raw_expr
                else raw_expr
            ),
        )
        for issue in issues
    )
    findings.extend(
        finding for finding in _classify_extern(path, raw_expr)
        if finding.construct == "Extern(@strategy, Shares = 0)" and photon_field == "entry_setup"
    )
    return findings


def _classify_runtime_identifier_legality(
    path: str,
    photon_field: str,
    raw_expr: str,
) -> list[AuditFinding]:
    try:
        expr = normalize_expression(
            _strip_extern_for_contract_check(raw_expr),
            source="realtest",
            resolve_functions=True,
        )
        unsupported = find_unsupported_runtime_identifiers(expr, photon_field)
    except Exception as exc:
        return [
            AuditFinding(
                "unsupported",
                path,
                "expression parse",
                "Expression could not be parsed for runtime-identifier legality.",
                f"{type(exc).__name__}: {exc}",
            )
        ]
    return [
        AuditFinding(
            "unsupported",
            path,
            identifier,
            f"Runtime identifier is not legal in Photon field '{photon_field}'.",
            _evidence("unsupported_s_state", raw_expr),
        )
        for identifier in unsupported
    ]


def _strip_extern_for_contract_check(expr: str) -> str:
    """Replace RealTest Extern()/Shares guards already classified by the auditor.

    The field-contract parser validates Photon expressions, while RealTest
    ``Extern(@strategy, ...)`` uses an ``@`` token that is classified separately
    by this module and by the importer. Leaving it in place would create a false
    "unsupported parse" result for a promoted flat-position gate.
    """
    ast = parse_special_form_expression(normalize_expression(expr, source="realtest", resolve_functions=True))

    def strip(node):
        if isinstance(node, FuncCall) and node.name.lower() in {"extern", "external"}:
            return Number(1.0)
        if isinstance(node, (FuncCall, CrossAgg)):
            return type(node)(node.name if isinstance(node, FuncCall) else node.func,
                              tuple(strip(arg) for arg in node.args))
        if isinstance(node, (BinOp, Compare)):
            return type(node)(node.op, strip(node.left), strip(node.right))
        if isinstance(node, UnaryOp):
            return UnaryOp(node.op, strip(node.operand))
        if isinstance(node, Offset):
            return Offset(strip(node.expr), strip(node.n))
        return node

    return _SHARES_ZERO_GATE.sub("1", ast_to_string(strip(ast)))


def _classify_import_notes(notes: Sequence[ConfigNote], *,
                           strat_data_names: Iterable[str] = ()) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    strat_data = {str(name).casefold() for name in strat_data_names}
    for note in notes:
        msg = note.message
        if (note.path.startswith("_portfolio.settings.") and note.path.count(".") == 2
            and (msg.startswith("RealTest setting '")
                 or rts_setting_policy(note.path.rsplit(".", 1)[-1])[0] == "applied")):
            # Already reported per key by the source-model classifier.
            continue
        field = note.path.rsplit(".", 1)[-1].lower()
        if (
            field
            in (_PYRAMIDING_FIELDS | _MULTI_CURRENCY_FIELDS | _THREE_PHASE_BAR_FIELDS)
            and "Unknown or unclassified RealTest strategy element" in msg
        ):
            # The structured strategy-gap classifier already records these as
            # recipe-required. Keep the importer error in ``import_notes`` so
            # execution still fails closed, but do not double-count it as a
            # second, less informative unsupported audit finding.
            continue
        if "Extern(@group" in msg and _SHARES_ZERO_GATE.search(note.original):
            continue
        if "Extern(@group" in msg and strat_data:
            # Extern(@Strategy, <StratData name>[n]) is executed by the run (no cross-strategy gate).
            reads = _EXTERN_GROUP_STRATDATA.findall(note.original)
            if (len(reads) == len(_EXTERN_GROUP_CALL.findall(note.original))
                    and all(name.casefold() in strat_data for name in reads)):
                continue
        cls = "first-class" if note.level == "info" else "recipe-required"
        if "Photon-native" in msg:
            cls = "translated"
        if " ignored:" in msg:
            cls = "translated"
        if "Unsupported" in msg or note.level == "error":
            cls = "unsupported"
        elif "#rank Extra" in msg or "requires cross-strategy" in msg:
            cls = "recipe-required"
        construct = note.source or "rts_import"
        original = note.original
        if "TestData" in msg:
            construct = "TestData"
        elif note.path == "_portfolio.test_scan":
            construct = "TestScan"
        elif note.path.startswith("_portfolio.settings.") and note.path.count(".") == 3:
            construct = note.path.rsplit(".", 1)[-1]
            original = _evidence("settings_policy", {
                "outcome": "error" if note.level == "error" else "ignored",
                "section": note.path.split(".")[2], "value": note.original,
            })
        elif note.path == "_portfolio.settings.OrderSettings":
            construct = "OrderSettings"
            original = _evidence("order_generation_settings", note.original)
        if "Bare VolRank is ambiguous" in msg:
            construct = "VolRank name collision"
        findings.append(
            AuditFinding(
                cls,
                note.path,
                construct,
                msg,
                original,
            )
        )
    return findings


def _dedupe_and_sort(findings: Sequence[AuditFinding]) -> list[AuditFinding]:
    seen: set[tuple[str, str, str, str]] = set()
    out: list[AuditFinding] = []
    for finding in findings:
        key = (
            finding.compatibility_class,
            finding.path,
            finding.construct,
            finding.message,
        )
        if key in seen:
            continue
        seen.add(key)
        if finding.compatibility_class in {
            "recipe-required",
            "live-rejected",
            "unsupported",
        }:
            finding = replace(
                finding,
                suggested_alternative=(
                    finding.suggested_alternative or _suggested_alternative(finding)
                ),
                replacement_or_recipe=_finding_pointer(finding),
            )
        out.append(finding)
    return sorted(
        out, key=lambda f: (_CLASS_ORDER[f.compatibility_class], f.path, f.construct)
    )


def _attach_source_spans(
    findings: Sequence[AuditFinding], text: str
) -> list[AuditFinding]:
    """Attach deterministic line/column spans without trusting importer paths.

    The importer deliberately normalizes the source model, so this lightweight
    index is kept separately to preserve where a user must edit the original RTS.
    """
    lines = text.splitlines()
    field_aliases = {value.lower(): key for key, value in _EXPR_FIELDS.items()}
    out: list[AuditFinding] = []
    for finding in findings:
        if finding.source_span is not None:
            out.append(finding)
            continue
        needles: list[str] = []
        if finding.path.startswith("_portfolio."):
            parts = finding.path.split(".")
            if len(parts) > 2:
                needles.append(parts[-1])
            needles.append(parts[1])
        elif "." in finding.path:
            tail = finding.path.rsplit(".", 1)[-1].lower()
            needles.append(field_aliases.get(tail, tail))
            needles.append(finding.path.split(".", 1)[0])
        needles.extend([finding.construct, finding.evidence])
        span = _first_source_span(lines, needles)
        out.append(replace(finding, source_span=span) if span else finding)
    return out


def _first_source_span(
    lines: Sequence[str], needles: Sequence[str]
) -> dict[str, int] | None:
    for needle in needles:
        candidate = str(needle or "").strip()
        if not candidate or candidate.startswith("{") or "finding_id=" in candidate:
            continue
        # Evidence may be a whole expression. A field/construct token is a more
        # stable locator when the exact normalized expression does not survive.
        tokens = [candidate]
        if len(candidate) > 80:
            tokens = [candidate[:80]]
        for token in tokens:
            for lineno, raw_line in enumerate(lines, start=1):
                line = _strip_inline_comment(raw_line)
                column = line.lower().find(token.lower())
                if column >= 0:
                    return {
                        "start_line": lineno,
                        "end_line": lineno,
                        "start_column": column + 1,
                        "end_column": column + len(token) + 1,
                    }
    return None


def _suggested_alternative(finding: AuditFinding) -> str:
    """Return one bounded next action for an unsupported migration finding."""
    construct = finding.construct.lower()
    path = finding.path.lower()
    if "orders" in construct:
        return (
            "Use the dry-run order-sheet artifact for review; use a separately certified "
            "PhotonTest live deployment for broker submission."
        )
    if "pyramiding" in construct:
        return (
            "Use PhotonTest's blended-position behavior or split entries into explicit strategies; "
            "do not assume per-lot RealTest parity."
        )
    if "datavaluefile" in construct or "data_value" in path:
        return (
            "Use the BYO-PIT membership recipe with effective_from/effective_to, an explicit "
            "entry membership gate, and preserved dataset provenance."
        )
    if "optimize" in construct:
        return (
            "Import the strategy, then configure a new PhotonTest Research/Optimize run; compare "
            "its search space and objective explicitly instead of assuming RealTest optimizer parity."
        )
    if "scan" in construct:
        return (
            "Recreate the scan as an explicit PhotonTest selection/export step before running the "
            "strategy; preserved Scan fields are metadata only."
        )
    if "extern" in construct:
        return (
            "Use the audited flat-position Extern(@strategy, Shares = 0) or cross-symbol "
            "Extern(SYMBOL, expr) form; otherwise rewrite the dependency as explicit portfolio state."
        )
    if "multi-currency" in construct:
        return (
            "Normalize data and cash to one declared base currency before import and preserve the "
            "conversion source in provenance."
        )
    if "three-phase" in construct:
        return (
            "Declare timeframe/session plus explicit EntryTime and ExitTime, then audit open and "
            "close behavior as separate timing cases."
        )
    if "runtime identifier" in finding.message.lower() or "s.*" in construct:
        return (
            "Replace the identifier with an audited field-context alias from the DSL field matrix, "
            "or move the calculation into an explicit supported series."
        )
    return (
        "Remove or rewrite this construct using a first-class PhotonTest field/workflow, then rerun "
        "the audit before execution."
    )


def _finding_pointer(finding: AuditFinding) -> str:
    """Route blocked audit findings to one existing recipe or roadmap authority."""
    haystack = " ".join(
        (finding.path, finding.construct, finding.message, finding.evidence)
    ).lower()
    for token, pointer in _FINDING_POINTERS.items():
        if token in haystack:
            return pointer
    if finding.compatibility_class == "recipe-required":
        return "docs/guides/migration/DSL_REALTEST_TO_PHOTON_TRANSLATION_GUIDE.md"
    return "docs/reference/dsl/DSL_REALTEST_COMPATIBILITY_MATRIX.md"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
