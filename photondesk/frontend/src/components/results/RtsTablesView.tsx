// An authored-RTS run's own output: the run_rts tables in executor order
// (columns and rows as run_rts returned them), the files the script saved and
// the paths it wrote outside the run. Orders also show the text order list; a
// Test shows RealTest's results window (its Results row, authored Graphs and the
// stats history) above the normal views.

import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { Download } from "lucide-react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { runFileUrl } from "@/api/runs";
import type { RtsRunKind, RtsTable, RunResult } from "@/types/run";
import { writeUrlView } from "@/utils/urlView";

const RtsGraphs = lazy(() => import("./RtsGraphs"));

type Cell = RtsTable["rows"][number][number];
interface Row {
  key: string;
  cells: Cell[];
}

const TABLE_TITLES: Record<string, string> = {
  testlist: "Optimization results",
  scan: "Scan results",
  orders: "Tomorrow's orders",
  stats: "Stats history",
  learn: "Learn skill",
};

function tableTitle(kind: RtsRunKind, name: string): string {
  if (kind === "rts_test" && name === "testlist") return "Test results";
  return TABLE_TITLES[name] ?? name;
}

function formatSize(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

/** A number short enough to read: 2 decimals from 1,000, 4 below, 3 significant digits under 0.001. */
function shortNumber(value: number): string {
  if (Number.isInteger(value)) return String(value);
  const size = Math.abs(value);
  return String(Number(size >= 1000 ? value.toFixed(2) : size >= 0.001 ? value.toFixed(4) : value.toPrecision(3)));
}

/** `exact`: numbers keep every digit (order prices and quantities). */
function RtsTableSection({ name, title, table, exact = false }: { name: string; title: string; table: RtsTable; exact?: boolean }) {
  const columns = useMemo<DataColumn<Row>[]>(
    () =>
      table.columns.map((label, index) => {
        const numeric = table.rows.some((row) => typeof row[index] === "number");
        return {
          key: String(index),
          label,
          align: numeric ? "right" : "left",
          value: numeric ? (row: Row) => (typeof row.cells[index] === "number" ? (row.cells[index] as number) : null) : undefined,
          text: (row: Row) => (row.cells[index] == null ? "" : String(row.cells[index])),
          render: exact ? undefined : (row: Row) => {
            const cell = row.cells[index];
            if (typeof cell !== "number") return cell == null ? "" : String(cell);
            const short = shortNumber(cell);
            return short === String(cell) ? short : <span title={String(cell)}>{short}</span>;
          },
        };
      }),
    [table, exact],
  );
  const rows = useMemo(() => table.rows.map((cells, index) => ({ key: String(index), cells })), [table]);
  return (
    <section className="flex flex-col min-h-0" data-testid={`rts-table-${name}`}>
      <h3 className="px-3 py-1.5 text-tiny font-semibold text-slate-300">
        {title} <span className="font-normal text-slate-500">· {rows.length} rows</span>
      </h3>
      <DataTable columns={columns} rows={rows} rowKey={(row) => row.key} ariaLabel={title} emptyText="No rows" />
    </section>
  );
}

/** The stats history can run to thousands of rows: rendered only when opened. */
function StatsHistory({ title, table }: { title: string; table: RtsTable }) {
  const [open, setOpen] = useState(false);
  return (
    <details data-testid="rts-stats-history" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="px-3 py-1.5 text-tiny font-semibold text-slate-300 cursor-pointer">
        {title} <span className="font-normal text-slate-500">· {table.rows.length} rows</span>
      </summary>
      {open && <RtsTableSection name="stats" title={title} table={table} />}
    </details>
  );
}

export default function RtsTablesView({ sessionId, run }: { sessionId: string; run: RunResult }) {
  // G5: an Optimize, Scan or Orders run is the whole results view, so the
  // address bar names it (a Test's results panel writes its own view).
  const ownView = run.kind !== "rts_test" && run.status === "completed";
  useEffect(() => {
    if (ownView) writeUrlView({ session: run.session_id, run: run.id, tab: null, baseline: null });
  }, [ownView, run.session_id, run.id]);
  const rts = run.rts;
  if (!rts) return null;
  const test = rts.kind === "rts_test";
  const tables = Object.entries(rts.tables).filter(([name]) => !(test && name === "stats"));
  const stats = test ? rts.tables.stats : undefined;
  return (
    <div className="flex flex-col min-h-0 overflow-auto" data-testid="rts-tables-view">
      {rts.files.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 px-3 py-1.5 border-b border-slate-800 text-mini">
          <span className="text-slate-500">Files</span>
          {rts.files.map((file) => (
            <a
              key={file.name}
              href={runFileUrl(sessionId, run.id, file.name)}
              download={file.name.split("/").pop()}
              className="inline-flex items-center gap-1 rounded border border-slate-700 px-1.5 py-0.5 text-slate-300 hover:text-slate-100 hover:border-slate-500"
            >
              <Download size={11} />
              {file.name}
              <span className="text-slate-500">{formatSize(file.size)}</span>
            </a>
          ))}
        </div>
      )}
      {(rts.external_paths ?? []).length > 0 && (
        <div className="px-3 py-1.5 border-b border-slate-800 text-mini" data-testid="rts-external-paths">
          <span className="text-slate-500">Written outside the run (not kept with it)</span>
          {rts.external_paths!.map((path) => (
            <div key={path} className="font-mono text-slate-300 break-all">{path}</div>
          ))}
        </div>
      )}
      {rts.warnings.map((warning) => (
        <div key={warning} className="px-3 py-1 text-mini text-amber-300 bg-amber-900/20">{warning}</div>
      ))}
      {rts.orders_text != null && (
        <pre
          data-testid="rts-orders-text"
          aria-label="Order list"
          className="mx-3 my-2 px-3 py-2 rounded border border-slate-800 bg-slate-950/60 font-mono text-mini text-slate-200 whitespace-pre overflow-x-auto"
        >
          {rts.orders_text}
        </pre>
      )}
      {tables.map(([name, table]) => (
        <RtsTableSection key={name} name={name} title={tableTitle(rts.kind, name)} table={table} exact={rts.kind === "rts_orders"} />
      ))}
      {stats && <Suspense fallback={null}><RtsGraphs stats={stats} /></Suspense>}
      {stats && <StatsHistory title={tableTitle(rts.kind, "stats")} table={stats} />}
    </div>
  );
}
