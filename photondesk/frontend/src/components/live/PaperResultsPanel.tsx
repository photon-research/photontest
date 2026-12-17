// Aggregate stored daily evidence without inferring returns or mixing currencies.
import { useEffect, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { PaperResults, ReportCost } from "@/types/live";
import { DASH, PnlCell, fmtNum, fmtPnlPct, errorText } from "./liveFormat";

type Day = PaperResults["days"][number];
const costText = (rows: ReportCost[]) => rows.map((r) => `${r.amount === null ? "Unavailable" : fmtNum(r.amount, 4)} ${r.currency}`).join("; ") || "Unavailable";
const DAY_COLUMNS: DataColumn<Day>[] = [
  { align: "left", key: "date", label: "Day", text: (r) => r.date },
  { key: "status", label: "Status", text: (r) => r.status },
  { key: "coverage", label: "Coverage", text: (r) => r.coverage ?? DASH },
  { key: "live", label: "Live return", value: (r) => r.live_return, text: (r) => r.live_return === null ? "Unavailable" : fmtPnlPct(r.live_return) },
  { key: "model", label: "Model return", text: () => "Unavailable" },
  { key: "fills", label: "Fill groups", value: (r) => r.fill_groups, text: (r) => String(r.fill_groups) },
  { key: "missed", label: "Missed / partial groups", value: (r) => r.missed_partial_groups, text: (r) => String(r.missed_partial_groups) },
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
  if (error) return <div className="text-mini text-red-400">Paper results unavailable: {error}</div>;
  if (!data) return <div className="text-mini text-slate-500">Loading paper results…</div>;
  if (data.days.length === 0) return <div className="text-mini text-slate-500">No daily reports yet, so no paper results. See the Reconciliation tab for the report folder.</div>;
  const t = data.totals;
  return <div className="space-y-3">
    <div className="text-mini text-amber-300">{data.returns_unavailable}</div>
    {data.live_pnl?.available && (
      <div className="text-mini text-slate-300" data-testid="paper-live-pnl">
        Book {data.live_pnl.book} · day <PnlCell value={data.live_pnl.day?.value} pct={data.live_pnl.day?.pct ?? null} currency={data.live_pnl.currency} />
        {" "}· since start <PnlCell value={data.live_pnl.since_start?.value} pct={data.live_pnl.since_start?.pct ?? null} currency={data.live_pnl.currency} />
      </div>
    )}
    <div className="text-mini text-slate-400">Recorded costs are separated by currency; coverage may be NOT_PROVEN. Fill groups compare day, owner, symbol and side. Entry-only rates are unavailable.</div>
    <div data-testid="paper-trust" className="text-mini text-slate-300 tabular-nums" title="Missed runs = days with no reportable cycles plus unreadable reports; halt days come from each day's saved account state">
      Trust: {data.trust.report_days} report days · {data.trust.match_days} MATCH / {data.trust.mismatch_days} MISMATCH / {data.trust.not_proven_days} NOT_PROVEN · {data.trust.exact_replay_days} exact-replay days · {data.trust.position_mismatch_days} position-mismatch days · {data.trust.missed_runs} missed runs · {data.trust.halt_days} halt days
    </div>
    <div className="flex flex-wrap gap-2">
      <Kpi label="Live return since start" value={t.live_return === null ? "Unavailable" : fmtPnlPct(t.live_return)}
        hint={data.live_pnl?.available ? data.live_pnl.basis : data.live_pnl?.reason ?? undefined} />
      <Kpi label="Backtest rerun return" value="Unavailable" />
      <Kpi label="Mean group slippage" value={t.mean_slippage_bps === null ? DASH : `${fmtNum(t.mean_slippage_bps, 2)} bps`} hint="Unweighted mean of priced comparison groups; positive = worse than model" />
      <Kpi label="Missed / partial groups" value={String(t.missed_partial_groups)} />
      <Kpi label="Fees by currency" value={costText(t.fees)} />
      <Kpi label="Funding by currency" value={costText(t.funding)} hint="Negative = paid" />
      <Kpi label="Report days" value={String(t.report_days)} />
    </div>
    <DataTable columns={DAY_COLUMNS} rows={data.days} rowKey={(r) => r.date} ariaLabel="Paper results by day" initialSort={[{ key: "date", desc: true }]} />
  </div>;
}
