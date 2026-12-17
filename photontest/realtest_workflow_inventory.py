"""Honest whole-application RealTest workflow inventory.

Expression support is tracked elsewhere; these rows describe migration workflows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


SCHEMA_VERSION = "photontest.realtest-workflow-inventory.v1"
STATUSES = frozenset({"direct", "translated", "recipe_required", "partial", "unsupported", "unknown"})


@dataclass(frozen=True)
class WorkflowCapability:
    capability_id: str
    label: str
    status: str
    priority: str
    replacement: str
    notes: str

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown workflow status: {self.status}")
        if self.status != "direct" and not self.replacement:
            raise ValueError(f"{self.capability_id} requires an explicit replacement/decision")


_ROWS = (
    WorkflowCapability("source_round_trip", "Source/includes and round-trip", "partial", "high", "Use imported normalized source plus the immutable source hash; exact formatting round-trip is not claimed.", "Includes and broader source directives remain bounded."),
    WorkflowCapability("import", "Import", "translated", "high", "Translate through rts_import and review rt-audit findings.", "Typed import metadata is preserved where execution semantics are unavailable."),
    WorkflowCapability("data", "Data", "partial", "high", "Use Photon data providers or a declared precomputed-data recipe.", "RealTest's proprietary data manager is not replicated."),
    WorkflowCapability("library", "Library and functions", "partial", "high", "Use supported DSL functions or a precomputed-column recipe.", "Function families are tracked by the construct registry."),
    WorkflowCapability("parameters", "Parameters and value lists", "translated", "high", "Map values to Photon optimizer/WFO parameter schemas.", "Exact desktop parameter UI is not claimed."),
    WorkflowCapability("settings", "Settings/account/cost/date/data", "partial", "high", "Map validated financial/timing settings and inspect the run receipt.", "Unsupported settings reject or require acknowledgement."),
    WorkflowCapability("strategy_orders", "Strategy/allocation/order lifecycle", "partial", "high", "Use supported engine semantics and R0-R6 reconciliation.", "Order/phase/account differences block parity promotion."),
    WorkflowCapability("benchmark", "Benchmark", "partial", "high", "Load an explicit benchmark series and record annualization/identity in the receipt.", "Native benchmark-strategy parity is not universal."),
    WorkflowCapability("optimization", "Optimization settings", "translated", "high", "Use Photon optimizer or true WFO with research provenance.", "Desktop optimizer UI/results are translated, not cloned."),
    WorkflowCapability("orders_mode", "Orders mode / desired orders", "recipe_required", "high", "Use the bounded native Orders translation for supported controls; review audit findings and output artifacts. Live submission remains unsupported.", "Orders supports a tested subset, not general Orders/desktop parity; account-dependent controls and unsupported order shapes are refused."),
    WorkflowCapability("custom_columns", "Results/Trades custom columns", "recipe_required", "medium", "Use Photon result metrics, reports, or an explicit postprocessing recipe.", "Arbitrary native custom-output formulas are not universal."),
    WorkflowCapability("scan_testdata", "Scan/TestData/TestScan", "partial", "demand_driven", "Use audit/trace exports and bounded comparison tools.", "Selected trace workflows exist; desktop scan parity is not general."),
    WorkflowCapability("charts_reports", "Charts/reports/export", "recipe_required", "low", "Use PhotonDesk charts and CSV/JSON/report exports.", "Exact RealTest desktop windows are intentionally not replicated."),
    WorkflowCapability("saved_results", "Saved comparison/application workflow", "translated", "medium", "Use PhotonDesk saved runs, comparisons, receipts and experiment registry.", "Artifact formats differ by design."),
)


def workflow_inventory() -> dict:
    rows = [asdict(row) for row in _ROWS]
    return {
        "schema_version": SCHEMA_VERSION,
        "denominator": len(rows),
        "scope": "whole_application_workflow_not_expression_compatibility",
        "rows": rows,
    }
