import { useMemo } from "react";
import { fixed } from "@/utils/metricFormat";
import DataTable, { tableXlsxSheet, type DataColumn } from "@/components/common/DataTable";
import type { WFWindow } from "@/types/analysis";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";

interface Props {
  windows: WFWindow[];
}

function fmtPct(v: number): string {
  const sign = v >= 0 ? "+" : "";
  return `${sign}${fixed(v * 100, 1)}%`;
}

function fmtConfig(config: Record<string, number | string>): string {
  // Short labels: drop the dotted prefix on each param key (engine.x -> x).
  return Object.entries(config)
    .map(([k, v]) => `${k.split(".").pop()}=${v}`)
    .join(", ");
}

const signClass = (v: number | null | undefined) => ((v ?? 0) >= 0 ? "text-green-400" : "text-red-400");

/** A signed metric column: green when >= 0, red otherwise; "—" when missing. */
function signedColumn(
  key: string,
  label: string,
  pick: (w: WFWindow) => number | null | undefined,
  format: (v: number) => string,
  numFmt: string,
  colour: (v: number | null | undefined) => string = signClass,
): DataColumn<WFWindow> {
  const text = (w: WFWindow) => {
    const v = pick(w);
    return v == null ? "—" : format(v);
  };
  return {
    key,
    label,
    value: (w) => pick(w) ?? null,
    text,
    render: (w) => <span className={colour(pick(w))}>{text(w)}</span>,
    numFmt,
  };
}

function windowColumns(hasIs: boolean, hasBestConfig: boolean): DataColumn<WFWindow>[] {
  const ratio = (v: number) => fixed(v, 2);
  const red = () => "text-red-400";
  const cols: (DataColumn<WFWindow> | false)[] = [
    { key: "n", label: "#", align: "left", value: (w) => w.window_number, text: (w) => String(w.window_number), numFmt: "0" },
    { key: "is_start", label: "IS Start", align: "left", text: (w) => w.is_start },
    { key: "is_end", label: "IS End", align: "left", text: (w) => w.is_end },
    { key: "oos_start", label: "OOS Start", align: "left", text: (w) => w.oos_start },
    { key: "oos_end", label: "OOS End", align: "left", text: (w) => w.oos_end },
    hasIs && signedColumn("is_return", "Return IS (ann.)", (w) => w.is_return, fmtPct, "0.0%"),
    signedColumn(
      hasIs ? "oos_annualized_return" : "oos_return",
      hasIs ? "Return OOS (ann.)" : "Return (cum.)",
      (w) => hasIs ? w.oos_annualized_return : w.oos_return,
      fmtPct,
      "0.0%",
    ),
    hasIs && signedColumn("is_sharpe", "Sharpe IS", (w) => w.is_sharpe, ratio, "0.00"),
    signedColumn("oos_sharpe", hasIs ? "Sharpe OOS" : "Sharpe", (w) => w.oos_sharpe, ratio, "0.00"),
    hasIs && signedColumn("is_max_dd", "Worst fall IS", (w) => w.is_max_dd, fmtPct, "0.0%", red),
    signedColumn("oos_max_dd", hasIs ? "Worst fall OOS" : "Worst fall", (w) => w.oos_max_dd, fmtPct, "0.0%", red),
    {
      key: "trades",
      label: "Trades",
      value: (w) => w.oos_trades ?? null,
      text: (w) => (w.oos_trades == null ? "—" : String(w.oos_trades)),
      numFmt: "0",
    },
    {
      key: "result",
      label: "Result",
      text: (w) => (w.profitable == null ? "error" : w.profitable ? "profitable" : "loss"),
      render: (w) =>
        w.profitable == null ? (
          <span className="text-amber-400" title={w.error ?? "Window failed"}>error</span>
        ) : (
          <span
            aria-label={w.profitable ? "profitable" : "loss"}
            className={`inline-block w-2 h-2 rounded-full ${w.profitable ? "bg-green-400" : "bg-red-400"}`}
          />
        ),
    },
    hasBestConfig && {
      key: "best_config",
      label: "Best Config",
      align: "left",
      text: (w) => (w.best_config ? fmtConfig(w.best_config) : "—"),
      render: (w) => (
        <span className="text-slate-400 font-mono text-micro">{w.best_config ? fmtConfig(w.best_config) : "—"}</span>
      ),
    },
  ];
  return cols.filter((c): c is DataColumn<WFWindow> => c !== false)
    // A saved table keeps the names it always had.
    .map((c) => ({ ...c, fileLabel: c.label.replace("Worst fall", "MaxDD") }));
}

export default function WFWindowsTable({ windows }: Props) {
  // True-WFO columns (Task 14 §4.b/§5.1): only shown when the optimizer
  // re-optimizes each window and emits IS metrics + a per-window winning config.
  // The legacy fixed-param rolling-OOS table (AnalysisTab) carries OOS only, so
  // these stay hidden there.
  const hasIs = windows.some((w) => w.paired_metrics || w.is_sharpe != null || w.is_return != null);
  const hasBestConfig = windows.some((w) => w.best_config && Object.keys(w.best_config).length > 0);
  const columns = useMemo(() => windowColumns(hasIs, hasBestConfig), [hasIs, hasBestConfig]);

  if (!windows.length) {
    return (
      <div className="flex items-center justify-center py-4 text-tiny text-slate-500">
        No windows
      </div>
    );
  }

  const handleExportCsv = () => {
    const headers = [
      "#", "IS Start", "IS End", "OOS Start", "OOS End",
      ...(hasIs ? ["IS Return (ann.)", "IS Sharpe", "IS Max DD"] : []),
      hasIs ? "OOS Return (ann.)" : "Return (cum.)", "OOS Sharpe", "OOS Max DD", "OOS Trades", "Profitable",
      ...(hasBestConfig ? ["Best Config"] : []),
    ];
    const rows = windows.map((w) => [
      String(w.window_number),
      w.is_start,
      w.is_end,
      w.oos_start,
      w.oos_end,
      ...(hasIs ? [String(w.is_return ?? ""), String(w.is_sharpe ?? ""), String(w.is_max_dd ?? "")] : []),
      String((hasIs ? w.oos_annualized_return : w.oos_return) ?? ""),
      String(w.oos_sharpe ?? ""),
      String(w.oos_max_dd ?? ""),
      String(w.oos_trades ?? ""),
      w.profitable == null ? "error" : w.profitable ? "true" : "false",
      ...(hasBestConfig ? [w.best_config ? fmtConfig(w.best_config) : ""] : []),
    ]);
    downloadCsv("rolling-oos-windows.csv", headers, rows);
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
          onClick={() => downloadXlsx("rolling-oos-windows.xlsx", [tableXlsxSheet("Windows", columns, windows)])}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
          title="Export to Excel (XLSX)"
        >
          XLSX
        </button>
      </div>
      <DataTable columns={columns} rows={windows} rowKey={(w) => String(w.window_number)} ariaLabel="Walk-forward windows" />
    </div>
  );
}
