import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { QualityReport } from "@/api/data";

interface Props {
  report: QualityReport;
}

type OhlcViolationKey = "high_lt_low" | "high_not_max" | "low_not_min" | "negative_prices";

const OHLC_VIOLATIONS: { key: OhlcViolationKey; label: string }[] = [
  { key: "high_lt_low", label: "high < low" },
  { key: "high_not_max", label: "high not bar max" },
  { key: "low_not_min", label: "low not bar min" },
  { key: "negative_prices", label: "negative prices" },
];

type StatsRow = [string, QualityReport["numeric_stats"][string]];

function statColumn(key: "min" | "max" | "mean", label: string): DataColumn<StatsRow> {
  return {
    key,
    label,
    value: ([, stats]) => stats[key] ?? null,
    text: ([, stats]) => stats[key]?.toFixed(2) ?? "—",
    render: ([, stats]) => <span className="text-slate-400">{stats[key]?.toFixed(2) ?? "—"}</span>,
  };
}

const STATS_COLUMNS: DataColumn<StatsRow>[] = [
  { key: "column", label: "Column", align: "left", text: ([col]) => col },
  statColumn("min", "Min"),
  statColumn("max", "Max"),
  statColumn("mean", "Mean"),
];

export default function DataQualityPanel({ report }: Props) {
  const hasMissing = Object.keys(report.missing_values).length > 0;
  const ohlc = report.ohlc_sanity;
  const ohlcHasViolations = ohlc.detected && ohlc.total_violations > 0;

  return (
    <div className="p-3 space-y-3 overflow-y-auto text-tiny">
      <div className="grid grid-cols-3 gap-2">
        <div className="bg-slate-800 rounded px-2 py-1.5">
          <div className="text-mini text-slate-500">Rows</div>
          <div className="text-slate-200 font-medium">{report.row_count.toLocaleString()}</div>
        </div>
        <div className="bg-slate-800 rounded px-2 py-1.5">
          <div className="text-mini text-slate-500">Columns</div>
          <div className="text-slate-200 font-medium">{report.column_count}</div>
        </div>
        <div className="bg-slate-800 rounded px-2 py-1.5">
          <div className="text-mini text-slate-500">Duplicates</div>
          <div className={`font-medium ${report.duplicate_rows > 0 ? "text-amber-400" : "text-slate-200"}`}>
            {report.duplicate_rows}
          </div>
        </div>
      </div>

      {report.date_range && (
        <div className="bg-slate-800 rounded px-2 py-1.5">
          <div className="text-mini text-slate-500 mb-0.5 flex items-center gap-1.5">
            <span>Date Range</span>
            <span className="text-micro uppercase tracking-wide text-slate-400 bg-slate-700 rounded px-1 py-px">
              {report.is_intraday ? "intraday" : "daily"}
            </span>
          </div>
          <div className="text-slate-300">
            {report.date_range[0]} — {report.date_range[1]}
            {report.date_gaps > 0 && (
              <span className="ml-2 text-amber-400">
                ({report.date_gaps} gap{report.date_gaps > 1 ? "s" : ""}
                {report.is_intraday ? " — missing bars" : ""})
              </span>
            )}
          </div>
        </div>
      )}

      {ohlc.detected && (
        <div className="bg-slate-800 rounded px-2 py-1.5">
          <div className="text-mini text-slate-500 mb-0.5">OHLC Sanity</div>
          {ohlcHasViolations ? (
            <div className="space-y-0.5">
              <div className="text-amber-400 font-medium">
                {ohlc.total_violations} violation{ohlc.total_violations > 1 ? "s" : ""}
              </div>
              {OHLC_VIOLATIONS.filter(({ key }) => ohlc[key] > 0).map(({ key, label }) => (
                <div key={key} className="flex justify-between text-slate-400">
                  <span>{label}</span>
                  <span className="text-amber-400">{ohlc[key]}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-emerald-400">valid (no OHLC violations)</div>
          )}
        </div>
      )}

      {report.symbols.length > 0 && (
        <div>
          <div className="text-mini text-slate-500 mb-1">Symbols ({report.symbols.length})</div>
          <div className="flex flex-wrap gap-1">
            {report.symbols.slice(0, 50).map((s) => (
              <span key={s} className="bg-slate-800 text-slate-300 px-1.5 py-0.5 rounded text-mini">{s}</span>
            ))}
            {report.symbols.length > 50 && (
              <span className="text-slate-500 text-mini">+{report.symbols.length - 50} more</span>
            )}
          </div>
        </div>
      )}

      {hasMissing && (
        <div>
          <div className="text-mini text-amber-400 mb-1">Missing Values</div>
          <div className="space-y-0.5">
            {Object.entries(report.missing_values).map(([col, count]) => (
              <div key={col} className="flex justify-between text-slate-400">
                <span>{col}</span>
                <span className="text-amber-400">{count} missing</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {Object.keys(report.numeric_stats).length > 0 && (
        <div>
          <div className="text-mini text-slate-500 mb-1">Numeric Column Stats</div>
          <DataTable
            columns={STATS_COLUMNS}
            rows={Object.entries(report.numeric_stats)}
            rowKey={([col]) => col}
            ariaLabel="Numeric column stats"
          />
        </div>
      )}
    </div>
  );
}
