// Alone and missed (plan 4.3, G4): run each strategy and StatsGroup by itself,
// with its own limits, next to its numbers inside the full book; then list the
// trades a part takes alone that the book did not take, grouped by reason, and
// the run's own refused entries when it recorded them.

import { useEffect, useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { useScriptJobStore } from "@/stores/scriptJobStore";
import { useScriptJob } from "@/hooks/useScriptJob";
import { formatMetric, money } from "@/utils/metricFormat";
import { reasonCounts, tradeStats, type UnitTradeStats } from "@/utils/scriptSweepStats";
import type { RunResult, TradeRecord } from "@/types/run";
import type { AloneAnalysis, MissedTrade, ScriptJobRow } from "@/types/scriptSweep";
import JobPicker from "../JobPicker";
import JobProgressBar from "../JobProgressBar";
import RefusedEntries from "./RefusedEntries";
import { shownMetric } from "../robustness/SweepCharts";
import { sessionDateLookup } from "@/utils/sessionDate";

interface Props {
  run: RunResult;
  sessionId: string;
  engineOptions?: Record<string, unknown>;
}

interface UnitRow {
  key: string;
  kind: string;
  name: string;
  row: ScriptJobRow;
  inBook: UnitTradeStats | null;
  missed: number;
}

const KIND: Record<string, string> = { strategy: "Strategy", statsgroup: "StatsGroup", portfolio: "Full book" };

const strategyOf = (t: { strategy?: string; strategy_name?: string }) => (t.strategy ?? t.strategy_name ?? "").toLowerCase();

const dash = "—";
const metricText = (row: ScriptJobRow, key: "NetProfit" | "CAGR" | "MaxDD" | "Sharpe" | "Trades") => {
  const v = row.status === "completed" ? shownMetric(row.metrics, key) : null;
  return v === null ? dash : formatMetric(key, v);
};

const day = (value: unknown) => (typeof value === "string" ? value.slice(0, 10) : value == null ? dash : String(value));

export default function AloneTab({ run, sessionId, engineOptions }: Props) {
  const allJobs = useScriptJobStore((s) => s.jobs[sessionId]);
  // Jobs measured against this run, or that ran the full book themselves.
  const jobs = useMemo(() => (allJobs ?? []).filter((j) => j.kind === "alone"), [allJobs]);
  const [selected, setSelected] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [reasonFilter, setReasonFilter] = useState<string | null>(null);

  useEffect(() => { void useScriptJobStore.getState().loadJobs(sessionId).catch(() => {}); }, [sessionId]);
  useEffect(() => {
    if (selected === null && jobs.length > 0) setSelected(jobs[0].id);
  }, [jobs, selected]);

  const { detail, progress, running } = useScriptJob(sessionId, selected);
  // Intraday runs show the trading session's date; daily runs keep the civil date.
  const sessionDateOf = useMemo(() => sessionDateLookup(run.equity_series), [run.equity_series]);
  const tradeDay = useMemo(
    () => (value: unknown) => (sessionDateOf?.(value) ?? day(value)),
    [sessionDateOf],
  );
  const analysis = detail?.analysis && "units" in detail.analysis ? (detail.analysis as AloneAnalysis) : null;
  const measuredRun = detail?.sweep.sweep_spec.portfolio_run_id ?? null;

  const start = async () => {
    setStarting(true);
    setStartError(null);
    try {
      setSelected(await useScriptJobStore.getState().startAlone(sessionId, run.kind === "rts_test" ? run.id : null, engineOptions));
      setReasonFilter(null);
    } catch (err) {
      setStartError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  // The book's trades: the job's own full-book run, else the open run it was measured against.
  const bookTrades = useMemo<(TradeRecord & { strategy?: string })[] | null>(() => {
    if (!analysis) return null;
    const own = analysis.units.find((u) => u.unit?.kind === "portfolio");
    if (own) return own.status === "completed" ? own.trades ?? [] : null;
    return measuredRun === run.id ? run.trades ?? [] : null;
  }, [analysis, measuredRun, run]);

  const units = useMemo<UnitRow[]>(() => {
    if (!analysis) return [];
    return analysis.units.filter((u) => u.unit?.kind !== "portfolio").map((row) => {
      const unit = row.unit!;
      const members = unit.kind === "strategy"
        ? new Set([unit.name.toLowerCase()])
        : new Set((row.trades ?? []).map(strategyOf));
      const inBook = bookTrades && (unit.kind === "strategy" || members.size > 0)
        ? tradeStats(bookTrades.filter((t) => members.has(strategyOf(t))))
        : null;
      const missed = analysis.missed_trades.filter((m) => m.unit.kind === unit.kind && m.unit.name === unit.name).length;
      return { key: `${unit.kind}:${unit.name}`, kind: unit.kind, name: unit.name, row, inBook, missed };
    });
  }, [analysis, bookTrades]);

  const reasons = useMemo(() => reasonCounts(analysis?.missed_trades ?? []), [analysis]);
  const missedRows = useMemo(
    () => (analysis?.missed_trades ?? []).map((m, i) => ({ ...m, key: i })).filter((m) => !reasonFilter || m.reason === reasonFilter),
    [analysis, reasonFilter],
  );

  const unitColumns = useMemo<DataColumn<UnitRow>[]>(() => [
    { key: "name", label: "Part", align: "left", text: (r) => `${KIND[r.kind] ?? r.kind} ${r.name}`,
      render: (r) => <span><span className="text-slate-500">{KIND[r.kind] ?? r.kind}</span> <span className="font-medium text-slate-200">{r.name}</span></span> },
    { key: "aloneTrades", label: "Trades alone", value: (r) => shownMetric(r.row.metrics, "Trades"), text: (r) => metricText(r.row, "Trades") },
    { key: "aloneNet", label: "Net alone", value: (r) => shownMetric(r.row.metrics, "NetProfit"), text: (r) => metricText(r.row, "NetProfit"), polarity: "higher" },
    { key: "aloneCagr", label: "CAGR alone", value: (r) => shownMetric(r.row.metrics, "CAGR"), text: (r) => metricText(r.row, "CAGR"), polarity: "higher" },
    { key: "aloneDd", label: "Max DD alone", value: (r) => shownMetric(r.row.metrics, "MaxDD"), text: (r) => metricText(r.row, "MaxDD"), polarity: "lower" },
    { key: "aloneSharpe", label: "Sharpe alone", value: (r) => shownMetric(r.row.metrics, "Sharpe"), text: (r) => metricText(r.row, "Sharpe"), polarity: "higher" },
    { key: "bookTrades", label: "Trades in book", title: "Closed trades of this part inside the full book", value: (r) => r.inBook?.trades ?? null, text: (r) => (r.inBook ? String(r.inBook.trades) : dash) },
    { key: "bookNet", label: "Net in book", title: "Profit of this part's trades inside the full book", value: (r) => r.inBook?.netProfit ?? null, text: (r) => (r.inBook ? money(r.inBook.netProfit) : dash), polarity: "higher" },
    { key: "missed", label: "Missed", title: "Trades taken alone but not in the full book", value: (r) => r.missed, text: (r) => String(r.missed) },
    { key: "note", label: "Note", align: "left", text: (r) => note(r.row),
      render: (r) => <span className={r.row.status === "failed" ? "text-negative" : "text-slate-500"} title={r.row.error}>{note(r.row)}</span> },
  ], []);

  const missedColumns = useMemo<DataColumn<MissedTrade & { key: number }>[]>(() => [
    { key: "part", label: "Part", align: "left", text: (m) => m.unit.name },
    { key: "strategy", label: "Strategy", align: "left", text: (m) => m.strategy ?? m.strategy_name ?? dash },
    { key: "symbol", label: "Symbol", align: "left", text: (m) => m.symbol ?? dash, className: "font-mono" },
    { key: "side", label: "Side", align: "left", text: (m) => m.side ?? dash },
    { key: "entry", label: "Entry", align: "left", text: (m) => tradeDay(m.entry_date), className: "font-mono" },
    { key: "exit", label: "Exit", align: "left", text: (m) => tradeDay(m.exit_date), className: "font-mono" },
    { key: "pnl", label: "P&L alone", value: (m) => (typeof m.pnl === "number" ? m.pnl : null), text: (m) => (typeof m.pnl === "number" ? money(m.pnl) : dash), polarity: "higher" },
    { key: "reason", label: "Why the book did not take it", align: "left", text: (m) => m.reason },
    { key: "owner", label: "Limit of", align: "left", title: "The section whose limit refused the entry", text: (m) => m.cap_owner ?? dash },
  ], [tradeDay]);

  const otherRun = !!measuredRun && measuredRun !== run.id;

  return (
    <div className="h-full overflow-auto p-3 space-y-3" data-testid="alone-tab">
      <div className="flex flex-wrap items-center gap-2">
        <div className="text-tiny text-slate-300 font-medium">What does each part do alone, and which trades did the full book miss?</div>
        <div className="flex-1" />
        {jobs.length > 0 && <JobPicker jobs={jobs} value={selected} onChange={(id) => { setSelected(id); setReasonFilter(null); }} label="Alone run" />}
        <button type="button" onClick={() => void start()} disabled={starting || running}
          className="px-3 py-1 rounded bg-accent text-white text-tiny font-medium disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
          data-testid="alone-start" title="Run every strategy and StatsGroup by itself with its own limits, and compare with this run">
          {starting ? "Starting…" : "Run each part alone"}
        </button>
      </div>
      {startError && <div className="text-tiny text-negative" role="alert">{startError}</div>}
      {jobs.length === 0 && !startError && (
        <div className="text-tiny text-slate-500">
          Each strategy and StatsGroup runs by itself, with its own limits. A trade it takes alone that this run did not
          take is a missed trade, shown with the reason when the run recorded one.
        </div>
      )}
      {detail && (running || !analysis) && (
        <JobProgressBar status={detail.sweep.status} progress={progress} noun="part"
          onStop={running ? () => void useScriptJobStore.getState().cancel(sessionId, detail.sweep.id).catch(() => {}) : undefined} />
      )}
      {analysis && (
        <>
          {otherRun && <div className="text-mini text-slate-500">Measured against another run of this script; numbers in the book are from that run.</div>}
          {analysis.error && <div className="text-tiny text-warning" role="alert">{analysis.error}</div>}
          <DataTable columns={unitColumns} rows={units} rowKey={(r) => r.key} ariaLabel="Each part alone and in the book" initialSort={[]} />
          <div className="flex flex-col gap-1.5" data-testid="missed-trades">
            <div className="text-tiny text-slate-300 font-medium">
              Missed trades: {analysis.missed_trades.length}
              {analysis.missed_trades.length === 0 && !analysis.error && <span className="text-slate-500 font-normal"> (the book took every trade the parts take alone)</span>}
            </div>
            {reasons.length > 0 && (
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Reasons">
                {reasons.map(({ reason, count }) => (
                  <button key={reason} type="button" aria-pressed={reasonFilter === reason}
                    onClick={() => setReasonFilter((f) => (f === reason ? null : reason))}
                    className={`px-2 py-0.5 rounded border text-tiny cursor-pointer ${reasonFilter === reason ? "border-accent bg-slate-800 text-slate-100" : "border-slate-700 text-slate-400 hover:text-slate-200"}`}
                    title="Show only these trades (click again for all)">
                    {reason} <span className="font-mono text-slate-500">{count}</span>
                  </button>
                ))}
              </div>
            )}
            {analysis.missed_trades.length > 0 && (
              <DataTable columns={missedColumns} rows={missedRows} rowKey={(m) => String(m.key)}
                ariaLabel="Missed trades" initialSort={[{ key: "entry", desc: false }]} />
            )}
          </div>
        </>
      )}
      <RefusedEntries runId={run.id} sessionDateOf={sessionDateOf} />
    </div>
  );
}

function note(row: ScriptJobRow): string {
  if (row.status === "failed") return `failed: ${row.error ?? "unknown error"}`;
  return (row.trades?.length ?? 0) === 0 ? "does nothing alone" : "";
}
