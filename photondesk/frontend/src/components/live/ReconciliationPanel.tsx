// Read the daily producer's stored evidence, never broker state.
import { useEffect, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { DailyReport, DailyReportListing } from "@/types/live";
import LiveVsBacktestChart from "./LiveVsBacktestChart";
import { DASH, fmtNum, errorText } from "./liveFormat";

type Tables = DailyReport["tables"];
const changed = (value: boolean | null | undefined) => value == null ? "NOT_PROVEN" : value ? "Yes" : "No";
const CYCLE_COLUMNS: DataColumn<Tables["cycles"][number]>[] = [
  { key: "event", label: "Cycle", text: (r) => r.event_id, align: "left" },
  { key: "bar", label: "Captured bar", text: (r) => r.bar, align: "left" },
  { key: "status", label: "Replay status", text: (r) => r.replay_status },
  { key: "orders", label: "Exact orders", text: (r) => changed(r.exact_orders) },
  { key: "engine", label: "Engine pin", text: (r) => changed(r.engine_pin) },
  { key: "options", label: "Options digest", text: (r) => changed(r.options_digest) },
  { key: "dependencies", label: "Dependencies", text: (r) => changed(r.dependencies) },
];
const POSITION_COLUMNS: DataColumn<Tables["positions"][number]>[] = [
  { key: "event", label: "Cycle", text: (r) => r.event_id, align: "left" },
  { key: "symbol", label: "Symbol", text: (r) => r.symbol, align: "left" },
  { key: "owner", label: "Owner", text: (r) => r.owner, align: "left" },
  { key: "model", label: "Model qty", value: (r) => r.model_quantity, text: (r) => fmtNum(r.model_quantity, 6) },
  { key: "live", label: "Owner estimate qty", value: (r) => r.live_quantity, text: (r) => fmtNum(r.live_quantity, 6) },
  { key: "status", label: "Status", text: (r) => r.status },
  { key: "basis", label: "Basis", text: (r) => r.live_basis, align: "left" },
];
const FILL_COLUMNS: DataColumn<Tables["fills"][number]>[] = [
  { key: "owner", label: "Owner", text: (r) => r.owner, align: "left" },
  { key: "symbol", label: "Symbol", text: (r) => r.symbol, align: "left" },
  { key: "side", label: "Side", text: (r) => r.side },
  { key: "modelqty", label: "Model qty", value: (r) => r.model_quantity, text: (r) => fmtNum(r.model_quantity, 6) },
  { key: "liveqty", label: "Live qty", value: (r) => r.live_quantity, text: (r) => fmtNum(r.live_quantity, 6) },
  { key: "model", label: "Model price", value: (r) => r.model_price, text: (r) => fmtNum(r.model_price, 4) },
  { key: "fill", label: "Fill price", value: (r) => r.fill_price, text: (r) => fmtNum(r.fill_price, 4) },
  { key: "slippage", label: "Slippage (bps)", value: (r) => r.slippage_bps, text: (r) => fmtNum(r.slippage_bps, 2) },
  { key: "status", label: "Status", text: (r) => r.status },
];
const DRIFT_COLUMNS: DataColumn<Tables["drift"][number]>[] = [
  { key: "event", label: "Cycle", text: (r) => r.event_id, align: "left" },
  { key: "cause", label: "Input comparison", text: (r) => r.cause, align: "left" },
  { key: "changed", label: "Changed", text: (r) => changed(r.changed) },
  { key: "output", label: "Output changed", text: (r) => r.output_changed === undefined ? DASH : changed(r.output_changed) },
  { key: "evidence", label: "Evidence", text: (r) => r.evidence, align: "left", className: "whitespace-normal!" },
];
const EQUITY_COLUMNS: DataColumn<Tables["equity"][number]>[] = [
  { key: "event", label: "Cycle", text: (r) => r.event_id, align: "left" },
  { key: "currency", label: "Currency", text: (r) => r.currency },
  { key: "live", label: "Live observation", value: (r) => r.live ?? r.live_cash ?? null, text: (r) => fmtNum(r.live ?? r.live_cash, 2) },
  { key: "model", label: "Model", value: (r) => r.model ?? r.model_cash ?? null, text: (r) => fmtNum(r.model ?? r.model_cash, 2) },
  { key: "delta", label: "Delta", value: (r) => r.delta ?? null, text: (r) => fmtNum(r.delta, 2) },
  { key: "status", label: "Status", text: (r) => r.status },
  { key: "basis", label: "Basis", text: (r) => r.live_basis ?? r.basis ?? DASH, align: "left", className: "whitespace-normal!" },
];
const FEE_COLUMNS: DataColumn<Tables["fees"][number]>[] = [
  { key: "currency", label: "Currency", text: (r) => r.currency },
  { key: "live", label: "Live fee", value: (r) => r.live_fee, text: (r) => fmtNum(r.live_fee, 4) },
  { key: "model", label: "Model fee", value: (r) => r.model_fee, text: (r) => fmtNum(r.model_fee, 4) },
  { key: "status", label: "Status", text: (r) => r.status },
  { key: "basis", label: "Basis", text: (r) => r.model_basis, align: "left", className: "whitespace-normal!" },
];
const FUNDING_COLUMNS: DataColumn<Tables["funding"][number]>[] = [
  { key: "currency", label: "Currency", text: (r) => r.currency },
  { key: "live", label: "Live amount", value: (r) => r.live_amount, text: (r) => fmtNum(r.live_amount, 4) },
  { key: "model", label: "Model amount", value: (r) => r.model_amount, text: (r) => fmtNum(r.model_amount, 4) },
  { key: "status", label: "Status", text: (r) => r.status },
  { key: "basis", label: "Evidence", text: (r) => r.evidence, align: "left", className: "whitespace-normal!" },
];
const SAMPLE_COLUMNS: DataColumn<Tables["slippage_samples"][number]>[] = [
  { key: "fill", label: "Physical fill", text: (r) => r.fill_key, align: "left" },
  { key: "symbol", label: "Symbol", text: (r) => r.symbol },
  { key: "venue", label: "Venue", text: (r) => r.venue },
  { key: "type", label: "Order", text: (r) => r.order_type },
  { key: "qty", label: "Qty", value: (r) => r.quantity, text: (r) => fmtNum(r.quantity, 6) },
  { key: "side", label: "Side", text: (r) => r.side },
  { key: "orderqty", label: "Requested qty", value: (r) => r.order_quantity, text: (r) => fmtNum(r.order_quantity, 6) },
  { key: "model", label: "Model price", value: (r) => r.model_price, text: (r) => fmtNum(r.model_price, 4) },
  { key: "price", label: "Fill price", value: (r) => r.fill_price, text: (r) => fmtNum(r.fill_price, 4) },
  { key: "currency", label: "Currency", text: (r) => r.currency },
  { key: "benchmark", label: "Benchmark", text: (r) => r.benchmark_status },
  { key: "approximate", label: "Approximate", text: (r) => changed(r.approximate) },
];
function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return <section><h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">{title}</h3>{children}</section>;
}
function ReportView({ report }: { report: DailyReport }) {
  const t = report.tables;
  const eq = t.equity.filter((r) => r.live != null && r.model != null);
  const currencies = new Set(eq.map((r) => r.currency));
  const points = currencies.size === 1 ? eq.map((r) => ({
    ts: t.cycles.find((c) => c.event_id === r.event_id)?.bar ?? r.event_id,
    live: r.live ?? null, backtest: r.model ?? null,
  })) : [];
  return <div className="space-y-4">
    <div className="rounded border border-slate-800 bg-slate-900/60 p-3 space-y-1 text-mini">
      <div className="text-slate-200">{report.summary}</div>
      <div className="text-amber-300">Report status: {report.status}</div>
      {t.coverage.map((r, i) => <div key={i} className="text-amber-300">Coverage: {r.status} — {r.evidence}</div>)}
      <div className="text-slate-400">{t.cycles.filter((c) => c.replay_status === "MATCH").length} of {t.cycles.length} cycles replayed exactly</div>
      {t.provenance.map((r) => <div key={r.event_id} className="font-mono text-micro text-slate-500 break-all">{r.event_id}: {r.engine_release} · {r.portfolio_version} · {r.options_digest ?? DASH} · {r.identity_status}</div>)}
      <div className="text-slate-400">Daily returns unavailable: no day-start equity in this report. Fault counts unavailable.</div>
    </div>
    <Section title="Replay evidence"><DataTable columns={CYCLE_COLUMNS} rows={t.cycles} rowKey={(r) => r.event_id} ariaLabel="Replay evidence" /></Section>
    <Section title="Equity observations">
      <div className="text-mini text-amber-300 mb-1">Cycle account observations can precede model bar closes. Timing status is shown below; this chart is not a return series.</div>
      <LiveVsBacktestChart points={points} filename={`live-vs-backtest-${report.deployment_id}-${report.date}`} title="Cycle equity: live observation vs model" yTitle={currencies.size === 1 ? eq[0].currency : "equity"} />
      <DataTable columns={EQUITY_COLUMNS} rows={t.equity} rowKey={(r) => `${r.event_id}:${r.model_cash != null ? "cash" : "equity"}`} ariaLabel="Equity evidence" />
    </Section>
    <Section title="Positions: model vs owner estimates">
      <div className="text-mini text-slate-400 mb-1">Owner estimates are approximate attribution. Physical broker quantity and value drift are unavailable in this report.</div>
      <DataTable columns={POSITION_COLUMNS} rows={t.positions} rowKey={(r) => `${r.event_id}:${r.owner}:${r.symbol}`} ariaLabel="Position drift" />
    </Section>
    <Section title="Ordered sensitivities">
      <div className="text-mini text-slate-400 mb-1">Ordered counterfactual comparisons do not establish unique causal attribution or dollar effects.</div>
      <DataTable columns={DRIFT_COLUMNS} rows={t.drift} rowKey={(r) => `${r.event_id}:${r.cause}:${r.evidence}`} ariaLabel="Ordered sensitivities" />
    </Section>
    <Section title="Fill comparisons and slippage">
      <div className="text-mini text-slate-400 mb-1">Grouped by reporting day, owner, symbol and side. Entry/exit classification unavailable. Positive slippage is worse than model price.</div>
      <DataTable columns={FILL_COLUMNS} rows={t.fills} rowKey={(r) => `${r.owner}:${r.symbol}:${r.side}`} ariaLabel="Fills and slippage" emptyText="No fill comparison groups this day" />
    </Section>
    <Section title="Missed or partial fill groups"><DataTable columns={FILL_COLUMNS} rows={t.fills.filter((r) => ["missed", "partial"].includes(r.status))} rowKey={(r) => `${r.owner}:${r.symbol}:${r.side}`} ariaLabel="Missed or partial fill groups" emptyText="No missed or partial groups" /></Section>
    <Section title="Physical fill samples"><DataTable columns={SAMPLE_COLUMNS} rows={t.slippage_samples} rowKey={(r) => r.fill_key} ariaLabel="Physical fill samples" /></Section>
    <Section title="Fees by currency"><DataTable columns={FEE_COLUMNS} rows={t.fees} rowKey={(r) => r.currency} ariaLabel="Fees by currency" /></Section>
    <Section title="Funding by currency"><DataTable columns={FUNDING_COLUMNS} rows={t.funding} rowKey={(r) => r.currency} ariaLabel="Funding by currency" /></Section>
  </div>;
}

export default function ReconciliationPanel({ deploymentId }: { deploymentId: string }) {
  const [listing, setListing] = useState<DailyReportListing | null>(null);
  const [date, setDate] = useState<string | null>(null);
  const [report, setReport] = useState<DailyReport | null>(null);
  const [listingError, setListingError] = useState<string | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setListing(null);
    setDate(null);
    setReport(null);
    setListingError(null);
    setReportError(null);
    api.listDailyReports(deploymentId)
      .then((data) => {
        if (cancelled) return;
        setListing(data);
        const dates = data.reports.filter((r) => r.date && !r.error).map((r) => r.date as string);
        setDate(dates.length ? dates[dates.length - 1] : null);
      })
      .catch((e: unknown) => { if (!cancelled) setListingError(errorText(e)); });
    return () => { cancelled = true; };
  }, [deploymentId]);

  useEffect(() => {
    let cancelled = false;
    setReport(null);
    setReportError(null);
    if (!date) return;
    api.getDailyReport(deploymentId, date)
      .then((data) => { if (!cancelled) { setReport(data); setReportError(null); } })
      .catch((e: unknown) => { if (!cancelled) setReportError(errorText(e)); });
    return () => { cancelled = true; };
  }, [deploymentId, date]);

  if (listingError) return <div className="text-mini text-red-400">Reconciliation reports unavailable: {listingError}</div>;
  if (!listing) return <div className="text-mini text-slate-500">Loading reports…</div>;
  if (!listing.configured) {
    return (
      <div className="text-mini text-slate-400">
        No report folder configured. Set <span className="font-mono">PHOTONDESK_LIVE_REPORTS_DIR</span> to the
        folder the daily live-vs-backtest report writes to, then restart PhotonDesk.
      </div>
    );
  }
  const bad = listing.reports.filter((r) => r.error);
  const good = listing.reports.filter((r) => r.date && !r.error);
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 text-mini">
        <label htmlFor="recon-date" className="text-slate-400">Day</label>
        <select
          id="recon-date"
          value={date ?? ""}
          onChange={(e) => setDate(e.target.value || null)}
          className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-200"
        >
          {good.map((r) => (
            <option key={r.date} value={r.date as string}>
              {r.date}{r.coverage && r.coverage !== "MATCH" ? ` (${r.coverage})` : ""}
            </option>
          ))}
        </select>
        <span className="text-slate-500">{good.length} report{good.length === 1 ? "" : "s"} in {listing.directory}</span>
      </div>
      {reportError && <div role="alert" className="text-mini text-red-400">Reconciliation report unavailable: {reportError}</div>}
      {bad.length > 0 && (
        <div className="text-mini text-amber-300">
          {bad.length} unreadable file{bad.length > 1 ? "s" : ""}: {bad.map((r) => r.error).join("; ")}
        </div>
      )}
      {good.length === 0 ? (
        <div className="text-mini text-slate-500">No daily report for this deployment yet.</div>
      ) : report ? (
        <ReportView report={report} />
      ) : (
        <div className="text-mini text-slate-500">Loading report…</div>
      )}
    </div>
  );
}
