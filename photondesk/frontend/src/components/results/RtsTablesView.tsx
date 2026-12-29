// An authored-RTS run's own output: the run_rts tables in executor order
// (columns and rows as run_rts returned them), the files the script saved and
// the paths it wrote outside the run. Orders also show the text order list. A
// Test shows on its Overview what the script itself asked for: its `Results:`
// columns, its `Graphs:` and, when opened, the stats history.

import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { Download } from "lucide-react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { getRunTable, runFileUrl } from "@/api/runs";
import type { RtsTable, RunResult } from "@/types/run";
import { writeUrlView } from "@/utils/urlView";

const RtsGraphs = lazy(() => import("./RtsGraphs"));

type Cell = RtsTable["rows"][number][number];
interface Row {
  key: string;
  cells: Cell[];
}

const TABLE_TITLES: Record<string, string> = {
  trials: "Tests, best first",
  testlist: "The script's own result list",
  scan: "Scan results",
  orders: "Tomorrow's orders",
  undecided_at_close: "Not known before the close",
  weights_at_last_close: "Weights at the last close",
  stats: "Stats history",
  learn: "Learn skill",
};

function formatSize(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

/** A number short enough to read: 2 decimals from 1,000, 4 below, 3 significant digits under 0.001. */
function shortNumber(value: number): string {
  if (Number.isInteger(value)) return String(value);
  const size = Math.abs(value);
  return String(Number(size >= 1000 ? value.toFixed(2) : size >= 0.001 ? value.toFixed(4) : value.toPrecision(3)));
}

/** The files the script saved, to download, and the paths it wrote elsewhere. */
export function RunFiles({ run }: { run: RunResult }) {
  const files = run.rts?.files ?? [];
  const outside = run.rts?.external_paths ?? [];
  return (
    <>
      {files.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-mini">
          <span className="text-slate-500">Files</span>
          {files.map((file) => (
            <a
              key={file.name}
              href={runFileUrl(run.session_id, run.id, file.name)}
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
      {outside.length > 0 && (
        <div className="text-mini" data-testid="rts-external-paths">
          <span className="text-slate-500">Written outside the run (not kept with it)</span>
          {outside.map((path) => <div key={path} className="font-mono text-slate-300 break-all">{path}</div>)}
        </div>
      )}
    </>
  );
}

/** `exact`: numbers keep every digit (order prices and quantities). */
function RtsTableSection({ name, title, table, note, exact = false }: { name: string; title: string; table: RtsTable; note?: string; exact?: boolean }) {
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
        {title} <span className="font-normal text-slate-500">· {rows.length} rows{note && ` · ${note}`}</span>
      </h3>
      <DataTable columns={columns} rows={rows} rowKey={(row) => row.key} ariaLabel={title} emptyText="No rows" />
    </section>
  );
}

/** The columns run_rts writes for a script without its own `Results:`: the key numbers again. */
const DEFAULT_RESULTS = ["Periods", "NetProfit", "Comp", "ROR", "MaxDD", "MAR", "Trades", "PctWins", "Expectancy",
  "AvgWin", "AvgLoss", "WinLen", "LossLen", "ProfitFactor", "Sharpe", "AvgExp", "MaxExp"].join();
/** The name, dates and test number in front of the result columns. */
const RESULT_ID = new Set(["Test", "Name", "Dates"]);
/** The stats columns of a script without its own `Graphs:`. */
const DEFAULT_STATS = new Set(["Date", "Strategy", "Equity", "Drawdown", "Daily"]);

/** A Test's stats history, fetched when `wanted`: it can hold tens of thousands of rows. */
function useStatsTable(run: RunResult, wanted: boolean): { table: RtsTable | null; error: string | null } {
  const [state, setState] = useState<{ runId: string; table: RtsTable | null; error: string | null } | null>(null);
  useEffect(() => {
    if (!wanted) return;
    let live = true;
    getRunTable(run.session_id, run.id, "stats").then(
      (table) => { if (live) setState({ runId: run.id, table, error: null }); },
      (e: unknown) => { if (live) setState({ runId: run.id, table: null, error: e instanceof Error ? e.message : String(e) }); },
    );
    return () => { live = false; };
  }, [run.session_id, run.id, wanted]);
  return state?.runId === run.id ? state : { table: null, error: null };
}

/** The script's own `Results:` columns and `Graphs:`; nothing for a script without them. */
export function ScriptResults({ run }: { run: RunResult }) {
  const { testlist, stats, ...others } = run.rts?.tables ?? {};
  const hasGraphs = !!stats?.columns.some((name) => !DEFAULT_STATS.has(name));
  const { table, error } = useStatsTable(run, hasGraphs);
  const own = testlist && testlist.columns.filter((name) => !RESULT_ID.has(name)).join() !== DEFAULT_RESULTS;
  return (
    <>
      {own && <RtsTableSection name="testlist" title="Test results" table={testlist} />}
      {Object.entries(others).map(([name, table]) => <RtsTableSection key={name} name={name} title={TABLE_TITLES[name] ?? name} table={table} />)}
      {error && <div className="px-3 py-1 text-mini text-negative" role="alert">Could not load the script's graphs: {error}</div>}
      {table && hasGraphs && <Suspense fallback={null}><RtsGraphs stats={table} /></Suspense>}
    </>
  );
}

export function StatsHistory({ run }: { run: RunResult }) {
  const [open, setOpen] = useState(false);
  const stats = run.rts?.tables?.stats;
  const { table, error } = useStatsTable(run, open && !!stats);
  if (!stats) return null;
  return (
    <details data-testid="rts-stats-history" className="border-t border-slate-800" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="px-3 py-1.5 text-tiny font-semibold text-slate-300 cursor-pointer">
        Stats history <span className="font-normal text-slate-500">· {(stats.row_count ?? stats.rows.length).toLocaleString()} rows</span>
      </summary>
      {open && (table ? <RtsTableSection name="stats" title="Stats history" table={table} />
        : <div className="px-3 py-1 text-mini text-slate-500">{error ? `Could not load it: ${error}` : "Loading…"}</div>)}
    </details>
  );
}

/** An order sheet as it is, of an Orders run or of the evening run. */
export function OrderList({ text }: { text: string }) {
  return (
    <pre
      data-testid="rts-orders-text"
      aria-label="Order list"
      className="mx-3 my-2 px-3 py-2 rounded border border-slate-800 bg-slate-950/60 font-mono text-mini text-slate-200 whitespace-pre overflow-x-auto"
    >
      {text}
    </pre>
  );
}

export default function RtsTablesView({ run }: { run: RunResult }) {
  // G5: an Optimize, Scan or Orders run is the whole results view, so the address bar names it.
  const ownView = run.status === "completed";
  useEffect(() => {
    if (ownView) writeUrlView({ session: run.session_id, run: run.id, tab: null, baseline: null });
  }, [ownView, run.session_id, run.id]);
  const rts = run.rts;
  if (!rts) return null;
  return (
    <div className="flex flex-col min-h-0 overflow-auto" data-testid="rts-tables-view">
      <div className="space-y-1.5 px-3 py-1.5 empty:hidden"><RunFiles run={run} /></div>
      {rts.warnings.map((warning) => (
        <div key={warning} className="px-3 py-1 text-mini text-amber-300 bg-amber-900/20">{warning}</div>
      ))}
      {rts.orders_text != null && <OrderList text={rts.orders_text} />}
      {Object.entries(rts.tables).map(([name, table]) => (
        <RtsTableSection key={name} name={name} title={TABLE_TITLES[name] ?? name} table={table}
          note={name === "trials" && rts.optimize?.percentages ? `percentages are ${rts.optimize.percentages}` : undefined} exact={rts.kind === "rts_orders"} />
      ))}
    </div>
  );
}
