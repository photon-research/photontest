"""Generated RealTest compatibility ledger from executable registries."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from photontest.realtest_support_registry import REALTEST_SUPPORT_ENTRIES
from photontest.realtest_workflow_inventory import workflow_inventory
from photontest.rts_additions import RTS_ADDITIONS


SCHEMA_VERSION = "photontest.realtest-compatibility-ledger.v1"

CURATED_DECISIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "timing.creation_time_prior_setup_stop",
        "construct": "creation-time prior accepted setup-stop re-evaluation",
        "mode": "unsupported",
        "runtime_status": "strict xfail; excluded from compatibility claims",
        "live_status": "unsupported",
        "evidence_tests": ["tests/test_engine_rt_daily_order_contract_photon.py"],
        "docs": ["docs/reference/REALTEST_COMPATIBILITY.md"],
        "notes": "Kept as an explicit strict xfail because the attempted fix changed capacity handling in other setup-stop scenarios.",
        "review_by": "2026-09-01",
    },
    {
        "id": "source.includes_macros",
        "construct": "general source macros and preprocessing directives",
        "mode": "unsupported",
        "runtime_status": "audit as unknown; execution blocked",
        "live_status": "unsupported",
        "evidence_tests": ["tests/test_realtest_audit.py"],
        "docs": ["docs/reference/REALTEST_COMPATIBILITY.md"],
        "notes": "Explicit file Include expansion is supported for bounded whole-section source composition; general macros and preprocessing remain unsupported.",
    },
)


def compatibility_ledger(*, root: Path | None = None) -> dict[str, Any]:
    base = root or Path(__file__).resolve().parents[1]
    registry_rows = []
    for entry in REALTEST_SUPPORT_ENTRIES:
        row = asdict(entry)
        row["source"] = "realtest_support_registry"
        row["evidence_paths_present"] = all((base / path).is_file() for path in entry.evidence_tests)
        row["doc_paths_present"] = all((base / path).is_file() for path in entry.docs)
        registry_rows.append(row)
    curated_rows = []
    for value in CURATED_DECISIONS:
        row = dict(value)
        row["source"] = "curated_decision"
        row["evidence_paths_present"] = all((base / path).is_file() for path in row["evidence_tests"])
        row["doc_paths_present"] = all((base / path).is_file() for path in row["docs"])
        curated_rows.append(row)
    workflows = workflow_inventory()
    additions = [{"name": row.name, "kind": row.kind, "lowering": row.lowering, "summary": row.summary,
                  "doc": f"docs/{row.doc_anchor}"} for row in RTS_ADDITIONS]
    return {
        "schema_version": SCHEMA_VERSION,
        "registry_rows": registry_rows,
        "curated_decisions": curated_rows,
        "workflow_inventory": workflows,
        "photontest_additions": additions,
        "counts": {
            "registry": len(registry_rows),
            "curated": len(curated_rows),
            "workflows": workflows["denominator"],
            "photontest_additions": len(additions),
        },
    }


def render_markdown(ledger: dict[str, Any]) -> str:
    lines = [
        "# Generated RealTest compatibility ledger",
        "",
        "> Generated from executable registries. Do not hand-edit; run `python tools/generate_realtest_compatibility_ledger.py`.",
        "",
        f"Schema: `{ledger['schema_version']}`",
        "",
        "## Construct support",
        "",
        "| ID | Construct | Mode | Runtime | Live | Evidence present |",
        "|---|---|---|---|---|---|",
    ]
    for row in [*ledger["registry_rows"], *ledger["curated_decisions"]]:
        lines.append(
            "| {id} | {construct} | {mode} | {runtime_status} | {live_status} | {present} |".format(
                **row,
                present="yes" if row["evidence_paths_present"] else "NO",
            )
        )
    lines.extend(
        [
            "",
            "## Engine contracts",
            "",
            "These research contracts apply within the bounded support below; they do not claim native or live parity.",
            "",
            "| Contract | Current behavior | Reference |",
            "|---|---|---|",
            "| Allocation | Combined, own or fixed-start basis, multiplied/divided by a positive constant; S.Alloc/Equity uses the close before the fill bar. OwnEquity and AccountEquity are distinct live formula reads; intraday imported equity reads refuse native look-ahead. | [Allocation and bases](REALTEST_COMPATIBILITY.md#allocation-formulas) |",
            "| Setup | Threads; parallel_indicators=True, max_workers=None (up to four physical cores, one in pooled optimizer/batch workers), setup_memory_fraction=0.5. Explicit workers override the cap; oversized tasks run alone. Results and run identity are unchanged. parallel_backend/process setup is removed. | [Setup options](ENGINE_OPTIONS_QUICK_REF.md#setup-on-many-cores) |",
            "| Missing bars | Calendar-clock decisions aggregate observed bars in each period. ThisClose entries need an execution bar; close-time rule exits can use the last observed period close. Fill-day routing and Weekly targets retain their documented limits. | [Missing-bar rules](REALTEST_COMPATIBILITY.md#daily-entries-on-hourly-bars-when-a-symbol-lacks-bars) |",
            "| PriceRound | Directional price_round_step_ge1/lt1 first, PriceRound last at order levels; final trade prices round after slippage. Explicit strategy steps override global rounding; historical ticks are not inferred. | [Rounding order](REALTEST_COMPATIBILITY.md#ambiguity-and-per-strategy-rounding) |",
            "| Imported MA | Physical symbol bars, full window by default/False, partial startup for UseAvailableBars True; missing expression values still poison the window. Static Extern uses the same kernel. | [Data inputs](REALTEST_COMPATIBILITY.md#import-and-shared-account-research-workflow) |",
            "| balances_v1 | Behavior changed from per-bar to calendar-date accrual: prior-close balances, first bar of a new date before activity, days/365.25, no first-date accrual, entry-price short bases and compounding cash postings. | [Account interest](REALTEST_COMPATIBILITY.md#account-setting-settlement-2026-10-04) |",
            "",
            "## Import outcomes",
            "",
            "- **Mapped:** supported forms use existing engine contracts; per-entry notes below state limits.",
            "- **Ignored:** output/workflow declarations, inactive valid mode settings, unreferenced TestData and TestScan outputs carry explicit notes. Native missing-scan controls produce warnings, not trading-field refusals.",
            "- **Refused:** native-invalid, unmapped economic and unsettled forms fail clearly; an entry's supported summary does not waive its listed refusals.",
            "- **Deliberately different:** execution stays causal. Intraday Benchmark entry-close reads, future DateBars and subminute value-file leaks refuse; supplied Daily values remain completed-only and unlagged parent MA refuses at an incomplete terminal session. Existing numerical limits and Photon-native meanings remain explicit in the notes.",
            "",
            "## Bounded support and evidence",
            "",
        ]
    )
    for row in [*ledger["registry_rows"], *ledger["curated_decisions"]]:
        lines.extend([
            f"### {row['construct']}",
            "",
            row["notes"],
            "",
            "References: " + ", ".join(
                f"[{Path(path).name}](../../{path})" for path in row["docs"]
            ),
            "",
        ])
    lines.extend(
        [
            "",
            "## PhotonTest additions",
            "",
            "Not RealTest. `shorthand` is imported as plain RealTest text; `engine` needs the PhotonTest engine; "
            "`tool` is never written in a script. Registry: `photontest/rts_additions.py`.",
            "",
            "| Addition | Kind | Lowering |",
            "|---|---|---|",
        ]
    )
    for row in ledger["photontest_additions"]:
        lines.append(f"| {row['name']} | {row['kind']} | {row['lowering']} |")
    lines.extend(
        [
            "",
            "## Whole-application workflows",
            "",
            "| Capability | Status | Replacement |",
            "|---|---|---|",
        ]
    )
    for row in ledger["workflow_inventory"]["rows"]:
        lines.append(
            f"| {row['label']} | {row['status']} | {row['replacement']} |"
        )
    lines.append("")
    return "\n".join(lines)
