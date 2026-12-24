import DataTable, { tableXlsxSheet, type DataColumn } from "@/components/common/DataTable";
import type { MetricDistribution, OriginalRank } from "@/types/analysis";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";

interface Props {
  summaryStats: Record<string, MetricDistribution> | null;
  originalRank: Record<string, OriginalRank> | null;
}

const METRIC_LABELS: Record<string, string> = {
  sharpe: "Sharpe",
  max_dd: "Worst fall",
  cagr: "Per year",
  final_return: "Final return",
};

function formatValue(metric: string, value: number): string {
  if (metric === "max_dd" || metric === "cagr" || metric === "final_return") {
    return (value * 100).toFixed(1) + "%";
  }
  return value.toFixed(2);
}

function rankColor(percentile: number): string {
  if (percentile < 5 || percentile > 95) return "text-red-400";
  if (percentile < 25 || percentile > 75) return "text-yellow-400";
  return "text-green-400";
}

interface McRow {
  metric: string;
  stats: MetricDistribution;
  rank?: OriginalRank;
}

const label = (metric: string) => METRIC_LABELS[metric] ?? metric;
/** A saved table keeps the names it always had. */
const fileLabel = (metric: string) => ({ max_dd: "MaxDD", cagr: "CAGR" })[metric] ?? label(metric);

function statColumn(key: string, title: string, pick: (s: MetricDistribution) => number): DataColumn<McRow> {
  return { key, label: title, value: (r) => pick(r.stats), text: (r) => formatValue(r.metric, pick(r.stats)) };
}

const COLUMNS: DataColumn<McRow>[] = [
  { key: "metric", label: "Metric", align: "left", text: (r) => label(r.metric), fileText: (r) => fileLabel(r.metric), className: "font-medium" },
  {
    key: "original",
    label: "Original",
    value: (r) => r.rank?.value ?? null,
    text: (r) => (r.rank ? formatValue(r.metric, r.rank.value) : "—"),
  },
  statColumn("mean", "Mean", (s) => s.mean),
  statColumn("median", "Median", (s) => s.median),
  statColumn("p5", "5th", (s) => s.p5),
  statColumn("p25", "25th", (s) => s.p25),
  statColumn("p75", "75th", (s) => s.p75),
  statColumn("p95", "95th", (s) => s.p95),
  {
    key: "rank",
    label: "Rank",
    value: (r) => r.rank?.percentile ?? null,
    text: (r) => (r.rank ? `${r.rank.percentile}th` : "—"),
    render: (r) =>
      r.rank ? <span className={`font-medium ${rankColor(r.rank.percentile)}`}>{r.rank.percentile}th</span> : "—",
  },
];

export default function MCSummaryTable({ summaryStats, originalRank }: Props) {
  if (!summaryStats) return null;

  const metrics = Object.keys(summaryStats);
  const rows: McRow[] = metrics.map((metric) => ({ metric, stats: summaryStats[metric], rank: originalRank?.[metric] }));
  const handleExportCsv = () => {
    const headers = [
      "Metric", "Original", "Original Percentile",
      "Mean", "Median", "Std", "5th", "25th", "75th", "95th",
    ];
    const num = (v: number | undefined) => (v === undefined ? "" : String(v));
    const rows = metrics.map((metric) => {
      const stats = summaryStats[metric];
      const rank = originalRank?.[metric];
      return [
        fileLabel(metric),
        num(rank?.value),
        num(rank?.percentile),
        num(stats.mean),
        num(stats.median),
        num(stats.std),
        num(stats.p5),
        num(stats.p25),
        num(stats.p75),
        num(stats.p95),
      ];
    });
    downloadCsv("monte-carlo-summary.csv", headers, rows);
  };

  return (
    <div className="overflow-x-auto">
      <div className="flex justify-end gap-2 mb-1">
        <button
          type="button"
          onClick={handleExportCsv}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
          title="Export to CSV"
        >
          CSV
        </button>
        <button
          type="button"
          onClick={() => downloadXlsx("monte-carlo-summary.xlsx", [tableXlsxSheet("Monte Carlo", COLUMNS, rows)])}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
          title="Export to Excel (XLSX)"
        >
          XLSX
        </button>
      </div>
      <DataTable columns={COLUMNS} rows={rows} rowKey={(r) => r.metric} ariaLabel="Monte Carlo summary" />
    </div>
  );
}
