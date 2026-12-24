import { useMemo } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { TargetResult } from "@/types/run";
import { money, num1 } from "@/utils/metricFormat";

function number(value: unknown, digits = 2): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString(undefined, { maximumFractionDigits: digits })
    : "—";
}

const finiteOrNull = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

/** A daily bar is a date; an intraday one keeps its time. */
const bar = (value: unknown) => String(value ?? "").replace(/T00:00:00(\.0+)?$/, "");

const CONSTRAINED = "The order is not exactly what the target asked for: whole lots, a limit on exposure or beta, a limit on new positions per turn, or the list of allowed symbols changed it.";

interface AdjustmentRow {
  id: string;
  adjustment: Record<string, unknown>;
  /** The target decision the adjustment belongs to (its event and the bar its formulas read). */
  decision: Record<string, unknown> | undefined;
  orders: Record<string, unknown>[];
  fills: Record<string, unknown>[];
}

const COLUMNS: DataColumn<AdjustmentRow>[] = [
  { key: "strategy", label: "Strategy", align: "left", text: (r) => String(r.adjustment.strategy_name ?? "") },
  {
    key: "symbol",
    label: "Symbol",
    align: "left",
    text: (r) => String(r.adjustment.symbol ?? ""),
    render: (r) => <span className="font-mono">{String(r.adjustment.symbol ?? "")}</span>,
  },
  { key: "event", label: "Event", align: "left", text: (r) => String(r.decision?.event ?? "") },
  {
    key: "decision_bar",
    label: "Decision bar",
    align: "left",
    text: (r) => bar(r.decision?.decision_bar),
    render: (r) => <span className="font-mono">{bar(r.decision?.decision_bar)}</span>,
  },
  {
    key: "target",
    label: "Target",
    value: (r) => finiteOrNull(r.adjustment.target_quantity),
    text: (r) => number(r.adjustment.target_quantity),
  },
  {
    key: "delta",
    label: "Approved Δ",
    value: (r) => finiteOrNull(r.adjustment.approved_delta),
    text: (r) => number(r.adjustment.approved_delta),
  },
  {
    key: "reason",
    label: "Reason",
    align: "left",
    text: (r) => String(r.adjustment.reason ?? ""),
    render: (r) => r.adjustment.reason === "constrained"
      ? <span title={CONSTRAINED} className="underline decoration-dotted">constrained</span>
      : String(r.adjustment.reason ?? ""),
  },
  {
    key: "details",
    label: "Details",
    align: "left",
    text: (r) => `${r.orders.length} order / ${r.fills.length} fill`,
    render: (r) => (
      <details className="text-left">
        <summary className="cursor-pointer text-indigo-400">{r.orders.length} order / {r.fills.length} fill</summary>
        <pre className="mt-2 max-w-xl overflow-auto text-mini text-slate-400">
          {JSON.stringify({ orders: r.orders, fills: r.fills }, null, 2)}
        </pre>
      </details>
    ),
  },
];

export default function RebalanceTab({ target }: { target?: TargetResult | null }) {
  const rows = useMemo<AdjustmentRow[]>(() => {
    const decisions = new Map((target?.decisions ?? []).map((decision) => [decision.decision_id, decision]));
    return (target?.adjustments ?? []).map((adjustment, index) => ({
      id: String(adjustment.adjustment_id ?? index),
      adjustment,
      decision: decisions.get(adjustment.decision_id),
      fills: target!.fills.filter((fill) => fill.adjustment_id === adjustment.adjustment_id),
      orders: target!.orders.filter((order) => {
        const metadata = order.metadata as Record<string, unknown> | undefined;
        return metadata?.target_adjustment_id === adjustment.adjustment_id;
      }),
    }));
  }, [target]);

  if (!target) {
    return (
      <div className="h-full flex items-center justify-center text-sm text-slate-500">
        No target-position activity for this run.
      </div>
    );
  }

  const metrics = target.metrics ?? {};
  return (
    <div className="h-full overflow-auto p-4 space-y-4" data-testid="rebalance-tab">
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        {([
          ["Asked for, all orders", finiteOrNull(metrics.requested_notional), money],
          ["Traded, all fills", finiteOrNull(metrics.filled_notional), money],
          ["Traded, times the starting account", finiteOrNull(metrics.turnover), num1],
        ] as [string, number | null, (v: number) => string][]).map(([label, value, format]) => (
          <div key={label} className="rounded border border-slate-800 bg-slate-900 px-3 py-2">
            <div className="text-mini text-slate-500">{label}</div>
            <div className="font-mono text-sm text-slate-200">{value === null ? "—" : format(value)}</div>
          </div>
        ))}
      </div>

      <div className="rounded border border-slate-800 overflow-hidden">
        <DataTable
          columns={COLUMNS}
          rows={rows}
          rowKey={(r) => r.id}
          ariaLabel="Target adjustments"
          emptyText="No target changes were required."
        />
      </div>
    </div>
  );
}
