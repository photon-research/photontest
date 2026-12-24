import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { fixed } from "@/utils/metricFormat";
import type { WfoStability } from "@/types/analysis";

interface Props {
  stability: WfoStability;
}

function fmt(value: number | string | boolean | null): string {
  if (value === null) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : fixed(value, 2);
  return String(value);
}

type DriftRow = [string, WfoStability["parameter_drift"][string]];

const DRIFT_COLUMNS: DataColumn<DriftRow>[] = [
  {
    key: "parameter",
    label: "Parameter",
    align: "left",
    text: ([parameter]) => parameter,
    render: ([parameter]) => <span className="font-mono text-slate-400">{parameter}</span>,
  },
  {
    key: "values",
    label: "Chosen value by window",
    align: "left",
    text: ([, points]) => points.map((point) => `${point.window_index}: ${fmt(point.value)}`).join(" → "),
    className: "font-mono",
  },
];

export default function WFOStabilityPanel({ stability }: Props) {
  const churn = stability.winner_churn.rate;
  const wfe = stability.wfe_distribution;
  const statuses = Object.entries(stability.window_status_counts);
  const drift = Object.entries(stability.parameter_drift);

  return (
    <div
      className="rounded-md border border-slate-800 bg-slate-950/40 p-2.5 space-y-2"
      data-testid="wfo-stability-panel"
    >
      <h5 className="text-tiny font-semibold text-slate-300">Stability</h5>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-mini">
        <div>
          <span className="text-slate-500">Winner churn </span>
          <span className="font-mono text-slate-300">
            {churn === null ? "—" : `${fixed(churn * 100, 1)}%`}
          </span>
        </div>
        <div>
          <span className="text-slate-500">WFE </span>
          <span className="font-mono text-slate-300">
            Median {wfe.median === null ? "—" : fixed(wfe.median, 2)} · IQR {wfe.iqr === null ? "—" : fixed(wfe.iqr, 2)}
          </span>
        </div>
        <div>
          <span className="text-slate-500">Windows </span>
          <span className="text-slate-300">
            {statuses.length ? statuses.map(([status, count]) => `${status} ${count}`).join(" · ") : "—"}
          </span>
        </div>
      </div>
      {drift.length > 0 && (
        <DataTable columns={DRIFT_COLUMNS} rows={drift} rowKey={([parameter]) => parameter} ariaLabel="Parameter drift" />
      )}
    </div>
  );
}
