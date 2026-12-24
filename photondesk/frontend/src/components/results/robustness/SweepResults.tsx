// One finished (or running) script sweep: summary tiles, the charts and every
// variant in a sortable table.

import { useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { formatMetric, metricLabel } from "@/utils/metricFormat";
import { numberLabel, percentile, sweepTiles, writtenVariant } from "@/utils/scriptSweepStats";
import { SCRIPT_METRICS, type ScriptJobRow, type ScriptMetric, type ScriptMetrics, type ScriptSweepAnalysis } from "@/types/scriptSweep";
import { EquityFan, GridHeatmap, MetricDistribution, NumberCurves, ReturnDrawdownScatter, shownMetric } from "./SweepCharts";

interface Props {
  analysis: ScriptSweepAnalysis;
  /** Written values of the swept numbers. */
  written: Record<string, number>;
  /** The swept numbers, in the order they were chosen. */
  names: string[];
  mode: string;
  /** The open run, used for "as written" when the sweep did not run the written numbers. */
  fallback: { label: string; metrics: ScriptMetrics; equity: { dates: string[]; values: number[] } | null } | null;
  onOpenRun?: (runId: string) => void;
}

function Tile({ label, value, hint, tone = "text-slate-200", testId }: { label: string; value: string; hint: string; tone?: string; testId?: string }) {
  return (
    <div className="flex-shrink-0 rounded-md bg-slate-900 border border-slate-800 px-3 py-2 min-w-[110px]" title={hint} data-tile={testId}>
      <div className="text-mini text-slate-500 uppercase tracking-wider">{label}</div>
      <div className={`text-sm font-mono font-semibold mt-0.5 ${tone}`}>{value}</div>
    </div>
  );
}

const fmt = (metric: ScriptMetric, v: number | null) => (v === null ? "—" : formatMetric(metric, v));
const tone = (v: number | null) => (v === null ? "text-slate-500" : v > 0 ? "text-positive" : v < 0 ? "text-negative" : "text-slate-200");

export default function SweepResults({ analysis, written, names, mode, fallback, onOpenRun }: Props) {
  const [metric, setMetric] = useState<ScriptMetric>("CAGR");
  const rows = analysis.variants;
  const tiles = useMemo(() => sweepTiles(rows), [rows]);
  const asWritten = useMemo(() => writtenVariant(rows, written), [rows, written]);
  const reference = asWritten
    ? { label: `variant #${asWritten.variant_id}`, metrics: asWritten.metrics ?? {}, equity: asWritten.equity ?? null }
    : fallback;
  const writtenCagr = reference ? shownMetric(reference.metrics, "CAGR") : null;
  const worst5 = tiles.cagrWorst5;

  const columns = useMemo<DataColumn<ScriptJobRow>[]>(() => [
    { key: "id", label: "#", value: (r) => Number(r.variant_id), text: (r) => r.variant_id },
    ...names.map((name): DataColumn<ScriptJobRow> => ({
      key: `n:${name}`,
      label: numberLabel({ name, line: 0 }).label,
      title: `${name} (written ${written[name] ?? "?"})`,
      value: (r) => r.numbers[name] ?? null,
      text: (r) => (r.numbers[name] === undefined ? "—" : String(Number(r.numbers[name].toPrecision(6)))),
      className: "font-mono",
    })),
    ...SCRIPT_METRICS.map((m): DataColumn<ScriptJobRow> => ({
      key: m,
      label: metricLabel(m),
      value: (r) => shownMetric(r.metrics, m),
      text: (r) => (r.status === "completed" ? fmt(m, shownMetric(r.metrics, m)) : "—"),
      polarity: m === "MaxDD" ? "lower" : m === "Trades" ? "neutral" : "higher",
    })),
    { key: "status", label: "Result", align: "left", text: (r) => (r.status === "completed" ? "ok" : `failed: ${r.error ?? ""}`),
      className: "max-w-[260px] truncate", render: (r) => (r.status === "completed" ? <span className="text-slate-500">ok</span> : <span className="text-negative" title={r.error}>failed</span>) },
  ], [names, written]);

  const twoOnGrid = names.length === 2 && mode !== "random" && analysis.grid.length > 0;

  return (
    <div className="space-y-3" data-testid="sweep-results">
      <div className="flex gap-2 overflow-x-auto" data-testid="sweep-tiles">
        <Tile testId="variants" label="Variants" value={`${tiles.completed}${tiles.failed ? ` + ${tiles.failed} failed` : ""}`}
          hint="Variants that finished, and those that failed" />
        <Tile testId="profitable" label="Make money" value={tiles.profitable === null ? "—" : `${Math.round(tiles.profitable * 100)}%`}
          hint="Share of finished variants with a positive net profit" tone={tiles.profitable === null ? "text-slate-500" : tiles.profitable >= 0.5 ? "text-positive" : "text-negative"} />
        <Tile testId="cagr-written" label="Per year as written" value={fmt("CAGR", writtenCagr)} tone={tone(writtenCagr)}
          hint={reference ? `The script with its written numbers (${reference.label})` : "The sweep did not run the written numbers; run the script to compare"} />
        <Tile testId="cagr-median" label="Median per year" value={fmt("CAGR", tiles.cagrMedian)} tone={tone(tiles.cagrMedian)} hint="Half the variants did better, half worse" />
        <Tile testId="cagr-worst5" label="Worst 5% per year" value={fmt("CAGR", worst5)} tone={tone(worst5)} hint="5 % of the variants did this badly or worse" />
        <Tile testId="worst-dd" label="Worst fall of any" value={fmt("MaxDD", tiles.worstMaxDD)} tone="text-negative" hint="The deepest drawdown of any variant" />
        {analysis.n_trials !== undefined && (
          <Tile testId="trials" label="Tries counted" value={String(analysis.n_trials)}
            hint="Distinct variants of this script tried on this data so far, in every sweep: the honest number of tries for overfitting checks" />
        )}
      </div>
      {analysis.error && <div className="text-tiny text-negative" role="alert">{analysis.error}</div>}
      <div className="flex items-center gap-2 text-tiny text-slate-400">
        <label htmlFor="sweep-metric">Show</label>
        <select id="sweep-metric" value={metric} onChange={(e) => setMetric(e.target.value as ScriptMetric)}
          className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-tiny text-slate-200">
          {SCRIPT_METRICS.map((m) => <option key={m} value={m}>{metricLabel(m)}</option>)}
        </select>
        <span className="text-slate-500">in the curves, the map and the spread. The white mark is the script as written.</span>
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <NumberCurves analysis={analysis} written={written} metric={metric} />
        {twoOnGrid && <GridHeatmap analysis={analysis} names={[names[0], names[1]]} written={written} metric={metric} />}
        <MetricDistribution rows={rows} metric={metric} writtenValue={reference ? shownMetric(reference.metrics, metric) : null} />
        <ReturnDrawdownScatter rows={rows} written={reference} />
      </div>
      {mode === "random" ? (
        <EquityFan fan={analysis.equity_fan} written={reference?.equity ?? null} />
      ) : (
        <div className="text-mini text-slate-500">The equity fan is drawn for random sweeps.</div>
      )}
      <div>
        <div className="text-mini text-slate-500 mb-1">
          Every variant. Click a header to sort{onOpenRun ? "; double-click a row to open its run" : ""}. Median {metricLabel(metric)}:{" "}
          {fmt(metric, percentile(rows.flatMap((r) => { const v = shownMetric(r.metrics, metric); return r.status === "completed" && v !== null ? [v] : []; }), 50))}
        </div>
        <DataTable
          columns={columns}
          rows={rows}
          rowKey={(r) => r.variant_id}
          ariaLabel="Sweep variants"
          initialSort={[{ key: "id", desc: false }]}
          onRowDoubleClick={onOpenRun ? (r) => { if (r.run_id) onOpenRun(r.run_id); } : undefined}
          rowClassName={(r) => (asWritten && r.variant_id === asWritten.variant_id ? "bg-slate-800/60" : "")}
        />
      </div>
    </div>
  );
}
