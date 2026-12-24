// Refused entries: every entry a limit turned away in this run, in the order it
// happened, one page at a time (a run can record many thousands). Only a Test
// run with "Refused entries" ticked records them.

import { useEffect, useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import RecordBox from "../RecordBox";
import { cachedRefusedEntries } from "@/components/compare/runDataCache";
import type { RefusedEntriesPage, RefusedEntry } from "@/types/compare";
import type { SessionDateOf } from "@/utils/sessionDate";

export const REFUSED_PAGE_SIZE = 100;

const OWNER: Record<string, string> = { strategy: "Strategy", stats_group: "StatsGroup", account: "Account" };

type Row = RefusedEntry & { index: number };

/** The engine's limit name as the script writes it: max_positions → MaxPositions. */
export const limitName = (cap: string) =>
  /^[a-z0-9]+(_[a-z0-9]+)*$/.test(cap) ? cap.split("_").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("") : cap;

/** Intraday runs show the trading session's date (the engine's session id); daily runs the civil date. */
const refusedColumns = (sessionDateOf?: SessionDateOf | null): DataColumn<Row>[] => [
  { key: "index", label: "#", value: (r) => r.index + 1, text: (r) => String(r.index + 1), className: "text-slate-500" },
  { key: "date", label: "Date", align: "left", text: (r) => sessionDateOf?.(r.date) ?? String(r.date).slice(0, 10), className: "font-mono" },
  { key: "strategy", label: "Strategy", align: "left", text: (r) => r.strategy },
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol, className: "font-mono" },
  { key: "limit", label: "Limit", align: "left", title: "The limit that turned the entry away", text: (r) => limitName(r.cap_name) },
  { key: "owner", label: "Limit of", align: "left", title: "The section whose limit it was",
    text: (r) => (r.cap_owner_type === "account" ? "Account" : `${OWNER[r.cap_owner_type] ?? r.cap_owner_type} ${r.cap_owner}`) },
];

export default function RefusedEntries({ runId, sessionDateOf }: { runId: string; sessionDateOf?: SessionDateOf | null }) {
  const columns = useMemo(() => refusedColumns(sessionDateOf), [sessionDateOf]);
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<RefusedEntriesPage | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { setOffset(0); }, [runId]);
  useEffect(() => {
    let live = true;
    setError(null);
    cachedRefusedEntries(runId, offset, REFUSED_PAGE_SIZE)
      .then((p) => { if (live) setPage(p); })
      .catch((err) => { if (live) setError(err instanceof Error ? err.message : String(err)); });
    return () => { live = false; };
  }, [runId, offset]);

  const rows = useMemo<Row[]>(
    () => (page && page.run_id === runId ? page.rows.map((r, i) => ({ ...r, index: page.offset + i })) : []),
    [page, runId],
  );

  if (error) return <div className="text-tiny text-negative" role="alert">Could not load the refused entries: {error}</div>;
  if (!page || page.run_id !== runId) return null;
  if (page.total === null) {
    return (
      <div className="flex flex-wrap items-center gap-2 text-mini text-slate-500" data-testid="refused-entries-off">
        This run did not record refused entries.
        <RecordBox what="include_refused_entries" hint />
      </div>
    );
  }
  const total = page.total;
  const last = Math.min(page.offset + page.rows.length, total);
  const button = "px-2 py-0.5 rounded border border-slate-700 text-tiny text-slate-300 hover:text-slate-100 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed";
  return (
    <div className="flex flex-col gap-1.5" data-testid="refused-entries">
      <div className="flex flex-wrap items-center gap-2">
        <div className="text-tiny text-slate-300 font-medium">
          Refused entries: {total.toLocaleString()}
          <span className="text-slate-500 font-normal"> (entries a limit turned away in this run, in the order they happened)</span>
        </div>
        <div className="flex-1" />
        <RecordBox what="include_refused_entries" />
        {total > REFUSED_PAGE_SIZE && (
          <div className="flex items-center gap-2" role="group" aria-label="Refused entries pages">
            <span className="text-mini text-slate-400" data-testid="refused-entries-range">
              {(page.offset + 1).toLocaleString()}–{last.toLocaleString()} of {total.toLocaleString()}
            </span>
            <button type="button" className={button} disabled={page.offset === 0}
              onClick={() => setOffset(Math.max(0, page.offset - REFUSED_PAGE_SIZE))}>Previous</button>
            <button type="button" className={button} disabled={last >= total}
              onClick={() => setOffset(page.offset + REFUSED_PAGE_SIZE)}>Next</button>
          </div>
        )}
      </div>
      {total > 0 && <DataTable columns={columns} rows={rows} rowKey={(r) => String(r.index)} ariaLabel="Refused entries" />}
    </div>
  );
}
