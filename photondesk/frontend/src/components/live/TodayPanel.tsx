// One day of a book in money: live, the backtest, the gap and what made it. The daily report on the server
// calculates; this shows its numbers as they are, and "not known" where it has none.
import { useEffect, useState } from "react";
import * as api from "@/api/live";
import { ApiError } from "@/api/client";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { DayPosition, DayReport, DayStrategy, DayTrade, LiveDays, LiveState } from "@/types/live";
import LiveVsBacktestChart from "./LiveVsBacktestChart";
import PaperResultsPanel from "./PaperResultsPanel";
import SleevePnlPanel from "./SleevePnlPanel";
import ReconciliationPanel from "./ReconciliationPanel";
import { DASH, LEVEL_BADGE, PnlCell, errorText, fmtNum, fmtPnl, fmtTime } from "./liveFormat";

const POLL_MS = 300_000; // the report runs a few times a day
const NOT_KNOWN = "not known";
const WORD_LEVEL = { OK: "ok", Look: "warning", Act: "critical" } as const;
const PARTS = [
  ["carried", "Carried over", "The day began with other shares than the backtest had, from an earlier miss"],
  ["size", "Size", "Live asked for a different number of shares"],
  ["missed", "Missed fills", "Filled shares differ from the asked ones, or only one side traded"],
  ["price", "Fill price", "The price difference on the shares both sides traded"],
  ["costs", "Costs", "Commissions and fees"],
  ["unexplained", "Unexplained", "The rest"],
] as const;

const Money = ({ value }: { value: number | null }) =>
  value === null ? <span className="italic text-slate-400">{NOT_KNOWN}</span> : <PnlCell value={value} />;
const shares = (value: number | null) => value === null ? NOT_KNOWN : fmtNum(value);
const span = (from: number | null, to: number | null) => from === to ? shares(from) : `${shares(from)} → ${shares(to)}`;
const price = (value: number | null, quantity: number | null) => quantity === 0 ? DASH : shares(value);

const money = <R extends { live: number | null; backtest: number | null; gap: number | null }>(): DataColumn<R>[] =>
  (["live", "backtest", "gap"] as const).map((key) => ({
    key, label: { live: "Live", backtest: "Backtest", gap: "Gap" }[key], value: (r) => r[key],
    text: (r) => r[key] === null ? NOT_KNOWN : fmtPnl(r[key]), render: (r) => <Money value={r[key]} />,
  }));
const POSITION_COLUMNS: DataColumn<DayPosition>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol },
  { key: "shares", label: "Live shares", title: "At the start and at the end of the day", text: (r) => span(r.live_open, r.live_end) },
  // A book that is not compared yet stores 0 shares for the backtest, which is no number.
  { key: "model", label: "Backtest shares", title: "At the start and at the end of the day",
    text: (r) => r.backtest === null ? NOT_KNOWN : span(r.model_open, r.model_end) },
  ...money<DayPosition>(),
];
const TRADE_COLUMNS: DataColumn<DayTrade>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol },
  { key: "side", label: "Side", align: "left", text: (r) => r.side },
  { key: "asked", label: "Live asked", value: (r) => r.asked, text: (r) => shares(r.asked) },
  { key: "filled", label: "Live filled", value: (r) => r.filled, text: (r) => shares(r.filled) },
  { key: "fill_price", label: "Live price", value: (r) => r.fill_price, text: (r) => price(r.fill_price, r.filled) },
  { key: "model", label: "Backtest shares", value: (r) => r.model_quantity, text: (r) => shares(r.model_quantity) },
  { key: "model_price", label: "Backtest price", value: (r) => r.model_price, text: (r) => price(r.model_price, r.model_quantity) },
];

/** Why there is no list of days, in one line. */
function listProblem(error: unknown): string {
  if (error instanceof ApiError && error.status === 404 && errorText(error) === "Not Found") {
    return "Update PhotonLive on the server to see days in money.";
  }
  if (error instanceof ApiError && error.status !== 503) return `The days could not be read: ${errorText(error)}`;
  return "Not connected to PhotonLive on the server. The days show here again once it answers.";
}

/** When the first day comes, and why there is none yet. */
function firstDay(active: boolean, state: LiveState | null): string {
  const why = "No result yet. A day shows here once its last prices and its fills are stored.";
  if (!active) return `${why} This book is switched off, so no day is coming until you enable it.`;
  if (state?.last_cycle_completed_at) {
    return `${why} The first one comes with the next daily report. If none comes within a day, check that the daily report runs on the server.`;
  }
  return `${why} The first one comes with the daily report after this book's first run${
    state?.next_cycle_due_at ? `, which is due ${fmtTime(state.next_cycle_due_at)}` : ""}.`;
}

export default function TodayPanel({ deploymentId, active, liveState, linkedDay = null, brief = false }: {
  deploymentId: string; active: boolean; liveState: LiveState | null; linkedDay?: string | null;
  /** The word, the sentence and the strategies only, for a phone. */
  brief?: boolean;
}) {
  const [list, setList] = useState<LiveDays | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(linkedDay);
  const [loaded, setLoaded] = useState<DayReport | null>(null);
  const [dayError, setDayError] = useState<string | null>(null);
  const [owner, setOwner] = useState<string | null>(null);
  const [details, setDetails] = useState(false);

  useEffect(() => { if (linkedDay) setPicked(linkedDay); }, [linkedDay]);
  useEffect(() => {
    let current = true;
    const load = () => api.getDays(deploymentId)
      .then((value) => { if (current) { setList(value); setProblem(null); } })
      .catch((e: unknown) => { if (current) setProblem(listProblem(e)); });
    void load();
    const timer = setInterval(load, POLL_MS);
    return () => { current = false; clearInterval(timer); };
  }, [deploymentId]);

  const days = list?.days ?? [];
  const date = days.length > 0 ? picked ?? days[days.length - 1].date : null;
  useEffect(() => { // again with each new list: a late fill or fee corrects a day
    if (!date) return;
    let current = true;
    api.getDay(deploymentId, date)
      .then((value) => { if (current) { setLoaded(value); setDayError(null); } })
      .catch((e: unknown) => { if (current) setDayError(errorText(e)); });
    return () => { current = false; };
  }, [deploymentId, date, list]);
  const pick = (day: string) => { setPicked(day); setDayError(null); };

  const full = loaded?.date === date ? loaded : null;
  const day = full ?? days.find((row) => row.date === date);
  // The server's sentence begins with its day ("Wed 16 Dec."): the word is about that finished day, not about now.
  const [, when, said] = /^(\w{3} \d{1,2} \w{3})\. (.*)$/s.exec(day?.sentence ?? "") ?? [null, day?.date, day?.sentence];
  const strategy = full?.strategies.find((row) => row.owner === owner);
  const positions = full?.positions.filter((row) => row.owner === owner) ?? [];
  const strategyColumns: DataColumn<DayStrategy>[] = [
    { key: "owner", label: "Strategy", align: "left", title: "Click a strategy for its positions and trades",
      text: (r) => r.owner, render: (r) => <>{r.owner === owner ? "▾" : "▸"} {r.owner}</> },
    ...money<DayStrategy>(),
  ];

  return (
    <section aria-label="Today" className="@container space-y-3">
      {problem && <div role="status" className="text-tiny text-amber-300">{problem}</div>}
      {!list && !problem && <div className="text-mini text-slate-500">Loading days...</div>}
      {list && days.length === 0 && <div className="text-tiny text-slate-300">{firstDay(active, liveState)}</div>}
      {date && (
        <div className="flex flex-wrap items-start gap-2">
          {day && <span className={`rounded border px-2 py-0.5 text-snug font-semibold ${LEVEL_BADGE[WORD_LEVEL[day.word]]}`}>{when}: {day.word}</span>}
          <p className="min-w-0 flex-1 basis-60 text-snug text-slate-100">{said}</p>
          <label className="text-mini text-slate-400">Day{" "}
            <select value={date} onChange={(e) => pick(e.target.value)}
              className={`rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-200 ${brief ? "min-h-[40px]" : ""}`}>
              {!days.some((row) => row.date === date) && <option value={date}>{date}</option>}
              {[...days].reverse().map((row) => <option key={row.date} value={row.date}>{row.date} · {row.word}</option>)}
            </select>
          </label>
        </div>
      )}
      {dayError && <div role="status" className="text-tiny text-amber-300">{dayError}</div>}
      {day && (
        <>
          {(day.why.length > 0 || day.mark || !!full?.notes.length) && (
            <ul aria-label="Reasons and notes" className="list-disc pl-5 text-mini text-slate-300">
              {day.why.map((line) => <li key={line}>{line}</li>)}
              {day.mark && <li>{day.mark}</li>}
              {full?.notes.map((line) => <li key={line} className="text-slate-400">Note: {line}</li>)}
            </ul>
          )}
          {!brief && <dl aria-label="What made the gap" className="grid grid-cols-3 gap-px overflow-hidden rounded border border-slate-800 bg-slate-800 @lg:grid-cols-6">
            {PARTS.map(([key, label, title]) => (
              <div key={key} title={title} className="bg-slate-900 px-2 py-1">
                <dt className="text-micro text-slate-400">{label}</dt>
                <dd className="text-tiny"><Money value={day[key]} /></dd>
              </div>
            ))}
          </dl>}
        </>
      )}
      {full && (
        <div className="space-y-2">
          <DataTable columns={strategyColumns} rows={full.strategies} rowKey={(r) => r.owner} ariaLabel="Strategies"
            focusedKey={owner} onFocusChange={setOwner} onRowClick={(r) => setOwner(r.owner === owner ? null : r.owner)}
            emptyText="No strategy held or traded anything this day" />
          {strategy && (
            <div className="space-y-2 border-l-2 border-slate-700 pl-2">
              <DataTable columns={POSITION_COLUMNS} rows={positions} rowKey={(r) => r.symbol} ariaLabel={`Positions of ${strategy.owner}`} />
              <DataTable columns={TRADE_COLUMNS} rows={full.trades.filter((r) => r.owner === strategy.owner)} rowKey={(r) => r.key}
                ariaLabel={`Trades of ${strategy.owner}`} emptyText="No trades to compare" />
              {positions.some((r) => r.gap === null) && (
                <div className="text-micro text-slate-400">Trades in a stock whose result is not known are not listed.</div>
              )}
              <div className="text-micro text-slate-400">These numbers rest on {strategy.basis}.</div>
            </div>
          )}
          <div className="text-micro text-slate-400">Amounts in {full.currency ?? "the account's currency"}. {full.not_counted}</div>
        </div>
      )}
      {!brief && list && days.length > 0 && (list.since_start.some((row) => row.compared) ? (
        <LiveVsBacktestChart title="Live and backtest since the start" filename={`live-days-${deploymentId}`}
          yTitle={full?.currency ?? "Profit"} selected={date} onPick={pick}
          points={list.since_start.map((row) => ({ ts: row.date, live: row.live, backtest: row.backtest, compared: row.compared }))} />
      ) : (
        <div className="text-mini text-slate-400">The chart starts with the first day that has both a live and a backtest result.</div>
      ))}
      {!brief && <details onToggle={(e) => setDetails(e.currentTarget.open)} className="border-t border-slate-800 pt-2">
        <summary className="cursor-pointer text-mini font-semibold text-slate-400">Details</summary>
        {details && (
          <div className="mt-2 space-y-4">
            <PaperResultsPanel deploymentId={deploymentId} />
            <SleevePnlPanel deploymentId={deploymentId} />
            <ReconciliationPanel deploymentId={deploymentId} />
          </div>
        )}
      </details>}
    </section>
  );
}
