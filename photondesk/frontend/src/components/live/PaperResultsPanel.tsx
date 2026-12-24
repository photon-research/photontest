// The stored daily reports side by side: fills, slippage and costs, without mixing currencies.
import { useEffect, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { PaperResults, ReportCost } from "@/types/live";
import { DASH, PnlCell, fmtNum, fmtPnlPct, errorText } from "./liveFormat";

type Day = PaperResults["days"][number];
const costText = (rows: ReportCost[]) => rows.map((r) => `${r.amount === null ? "Unavailable" : fmtNum(r.amount, 4)} ${r.currency}`).join("; ") || "Unavailable";
const STATUS: Record<string, string> = { MATCH: "Agrees", MISMATCH: "Differs", NOT_PROVEN: "Not proven" };
const statusText = (code: string | null) => code === null ? DASH : STATUS[code] ?? code;
const DAY_COLUMNS: DataColumn<Day>[] = [
  { align: "left", key: "date", label: "Day", text: (r) => r.date },
  { key: "status", label: "Status", text: (r) => statusText(r.status) },
  { key: "coverage", label: "Coverage", text: (r) => statusText(r.coverage) },
  { key: "live", label: "Live return", value: (r) => r.live_return, text: (r) => r.live_return === null ? "Unavailable" : fmtPnlPct(r.live_return) },
  { key: "fills", label: "Fill groups", value: (r) => r.fill_groups, text: (r) => String(r.fill_groups ?? DASH) },
  { key: "missed", label: "Missed / partial groups", value: (r) => r.missed_partial_groups, text: (r) => String(r.missed_partial_groups ?? DASH) },
  { key: "slip", label: "Mean group slippage (bps)", value: (r) => r.mean_slippage_bps, text: (r) => fmtNum(r.mean_slippage_bps, 2) },
  { key: "fees", label: "Fees by currency", text: (r) => costText(r.fees) },
  { key: "funding", label: "Funding by currency", text: (r) => costText(r.funding) },
];
function Kpi({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return <div className="rounded border border-slate-800 bg-slate-900/60 px-3 py-2 min-w-[120px]" title={hint}>
    <div className="text-micro uppercase tracking-wider text-slate-500">{label}</div>
    <div className="text-reg font-semibold text-slate-200 tabular-nums">{value}</div>
  </div>;
}
export default function PaperResultsPanel({ deploymentId }: { deploymentId: string }) {
  const [data, setData] = useState<PaperResults | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.getPaperResults(deploymentId).then((value) => { setData(value); setError(null); })
      .catch((e: unknown) => setError(errorText(e)));
  }, [deploymentId]);
  if (error) return <div className="text-mini text-red-400">Daily reports unavailable: {error}</div>;
  if (!data) return <div className="text-mini text-slate-500">Loading daily reports…</div>;
  const trust = <div data-testid="paper-trust" className="text-mini text-slate-300 tabular-nums" title="Missed runs = events that were due and did not run (missed, stopped by an error, or blocked before the book could trade, such as by a broker that did not answer), from the daemon's records; a day waits until its last bar and fills are stored; halt days come from each day's saved account state">
    {data.trust.report_days} report days: {data.trust.match_days} agree with the backtest, {data.trust.mismatch_days} differ, {data.trust.not_proven_days} not proven · {data.trust.exact_replay_days} replayed exactly · {data.trust.position_mismatch_days} with other positions · {data.trust.waiting_days} waiting for data · {data.trust.missed_runs === null ? "missed runs not known" : `${data.trust.missed_runs} missed runs`} · {data.trust.failed_reports} unreadable reports · {data.trust.halt_days} halt days
  </div>;
  if (data.totals.report_days === 0) return <div className="space-y-3">
    <div className="text-mini text-slate-500">No daily reports yet. See the Reconciliation tab for the report folder.</div>
    {trust}
  </div>;
  const t = data.totals;
  return <div className="space-y-3">
    {data.live_pnl?.available && (
      <div className="text-mini text-slate-300" data-testid="paper-live-pnl">
        Book {data.live_pnl.book} · day <PnlCell value={data.live_pnl.day?.value} pct={data.live_pnl.day?.pct ?? null} currency={data.live_pnl.currency} />
        {" "}· since start <PnlCell value={data.live_pnl.since_start?.value} pct={data.live_pnl.since_start?.pct ?? null} currency={data.live_pnl.currency} />
      </div>
    )}
    <div className="text-mini text-slate-400">Recorded costs are separated by currency; a day's coverage may be not proven. Fill groups compare day, strategy, symbol and side. Entry-only rates are unavailable.</div>
    {trust}
    <div className="flex flex-wrap gap-2">
      <Kpi label="Live return since start" value={t.live_return === null ? "Unavailable" : fmtPnlPct(t.live_return)}
        hint={data.live_pnl?.available ? data.live_pnl.basis : data.live_pnl?.reason ?? undefined} />
      <Kpi label="Mean group slippage" value={t.mean_slippage_bps === null ? DASH : `${fmtNum(t.mean_slippage_bps, 2)} bps`} hint="Unweighted mean of priced comparison groups; positive = worse than model" />
      <Kpi label="Missed / partial groups" value={String(t.missed_partial_groups)} />
      <Kpi label="Fees by currency" value={costText(t.fees)} />
      <Kpi label="Funding by currency" value={costText(t.funding)} hint="Negative = paid" />
      <Kpi label="Report days" value={String(t.report_days)} />
    </div>
    <DataTable columns={DAY_COLUMNS} rows={data.days} rowKey={(r) => r.date} ariaLabel="Daily reports" initialSort={[{ key: "date", desc: true }]} />
  </div>;
}
