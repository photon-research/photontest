// The line above a run's results (G2): which script, money in and out, the data
// it read, funding, and which run the numbers are compared with.

import { useState } from "react";
import { FileCode2, Pin, PinOff, TriangleAlert } from "lucide-react";
import { money } from "@/utils/metricFormat";
import { fundingMoney } from "./StatCards";
import SessionNotesField from "@/components/session/SessionNotesField";
import { saveRunNotes } from "@/stores/runCache";
import { baselineCaption, baselineTitle, type BaselineRef } from "@/utils/runBaseline";
import type { RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  sessionName?: string;
  /** The run the stat cards compare with (pinned baseline or previous run). */
  baseline: BaselineRef | null;
  /** This run is the portfolio's pinned baseline. */
  isBaseline: boolean;
  onPin: () => void;
  onUnpin: () => void;
  pinError?: string | null;
}

const fileName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path;

/** "default (default_data setting)" -> "the default_data setting". */
function defaultOrigin(origin: string): string | null {
  const match = /^default\s*\((.*)\)\s*$/.exec(origin);
  if (!match) return origin.startsWith("default") ? "the default dataset setting" : null;
  const where = match[1];
  return where.includes("setting") ? `the ${where}` : where;
}

function seconds(ms: number): string {
  const s = ms / 1000;
  return s < 10 ? `${s.toFixed(1)} s` : `${Math.round(s)} s`;
}

function shortBar(stamp: string | null): string {
  if (!stamp) return "?";
  return stamp.endsWith(" 00:00:00") ? stamp.slice(0, 10) : stamp.replace(/:00$/, "");
}

export default function RunHeader({ run, sessionName, baseline, isBaseline, onPin, onUnpin, pinError }: Props) {
  const metrics = run.metrics ?? {};
  const capital = metrics["Initial Capital"];
  const finalEquity = metrics["Final Equity"];
  const bars = run.equity_series?.dates.length ?? null;
  const used = run.rts?.data_used ?? null;
  const dataSource =
    used?.source ?? (typeof run.portfolio_config?.data_source === "string" ? run.portfolio_config.data_source : null);
  const funding = run.rts?.funding;
  const fromDefault = used ? defaultOrigin(used.origin) : null;
  const name = sessionName ?? `Portfolio ${run.session_id.slice(0, 6)}`;

  // Notes being saved or not saved, by run: a failed save keeps its text here.
  const [drafts, setDrafts] = useState<Record<string, { text: string; failed: boolean } | undefined>>({});
  const draft = drafts[run.id];
  const saveNote = async (text: string) => {
    const id = run.id;
    const mine = { text, failed: false };
    const failed = { text, failed: true };
    setDrafts((all) => ({ ...all, [id]: mine }));
    const saved = await saveRunNotes(id, text).then(() => true, () => false);
    // A newer edit of the same note keeps its own state.
    setDrafts((all) => (all[id] === mine ? { ...all, [id]: saved ? undefined : failed } : all));
  };

  const openScript = () =>
    window.dispatchEvent(
      new CustomEvent("photondesk:open-session", {
        detail: { sessionId: run.session_id, name, runId: run.id },
      }),
    );

  const sep = <span className="text-slate-700" aria-hidden="true">·</span>;

  return (
    <div className="flex-shrink-0 border-b border-slate-800 bg-slate-950 px-3 py-1.5 text-mini" data-testid="run-header">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
        <button
          type="button"
          onClick={openScript}
          title="Open this script's portfolio"
          className="inline-flex items-center gap-1 font-semibold text-slate-200 hover:text-indigo-300 cursor-pointer"
        >
          <FileCode2 size={12} aria-hidden="true" />
          {name}
        </button>
        <span className="font-mono text-slate-500">#{run.run_number}</span>
        {capital !== undefined && finalEquity !== undefined && (
          <>
            {sep}
            <span className="font-mono text-slate-300" data-testid="run-header-capital">
              {money(capital)} → {money(finalEquity)}
            </span>
          </>
        )}
        {used && (
          <>
            {sep}
            <span className="text-slate-400">{used.symbols} {used.symbols === 1 ? "symbol" : "symbols"}</span>
          </>
        )}
        {bars !== null && (
          <>
            {sep}
            <span className="text-slate-400">{bars.toLocaleString()} bars</span>
          </>
        )}
        {run.duration_ms != null && (
          <>
            {sep}
            <span className="text-slate-400" title="Run time">{seconds(run.duration_ms)}</span>
          </>
        )}
        <div className="flex-1" />
        {isBaseline ? (
          <span className="inline-flex items-center gap-1.5">
            <span className="rounded border border-amber-500/60 bg-amber-500/10 px-1.5 text-amber-300" data-testid="run-header-baseline">
              Baseline
            </span>
            <button
              type="button"
              onClick={onUnpin}
              className="inline-flex items-center gap-1 text-slate-500 hover:text-slate-300 cursor-pointer"
              title="Stop comparing other runs with this one"
            >
              <PinOff size={11} aria-hidden="true" /> Unpin
            </button>
          </span>
        ) : (
          <span className="inline-flex items-center gap-2">
            {baseline && (
              <span
                className={baseline.pinned ? "text-amber-300" : "text-slate-500"}
                title={baselineTitle(baseline)}
                data-testid="run-header-compare"
              >
                {baselineCaption(baseline)}
              </span>
            )}
            <button
              type="button"
              onClick={onPin}
              className="inline-flex items-center gap-1 text-slate-500 hover:text-amber-300 cursor-pointer"
              title="Compare every other run of this portfolio with this one"
            >
              <Pin size={11} aria-hidden="true" /> Pin as baseline
            </button>
          </span>
        )}
      </div>
      <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-slate-500">
        <SessionNotesField
          key={run.id}
          label="Run note"
          placeholder="Add a note to this run..."
          notes={draft?.text ?? run.notes ?? ""}
          onChange={(text) => void saveNote(text)}
        />
        {dataSource && (
          <span title={dataSource} data-testid="run-header-data">
            Data: <span className="text-slate-300">{fileName(dataSource)}</span>
            {used && (
              <span>
                {" "}({used.rows.toLocaleString()} rows, {shortBar(used.first_bar)} to {shortBar(used.last_bar)})
              </span>
            )}
          </span>
        )}
        {funding != null && (
          <>
            {dataSource && sep}
            <span data-testid="run-header-funding" title="Settings Funding summed over all trades; the rates come from the data file">
              Funding:{" "}
              <span className={`font-mono ${funding < 0 ? "text-negative" : funding > 0 ? "text-positive" : "text-slate-300"}`}>
                {funding > 0 ? "+" : funding < 0 ? "-" : ""}{fundingMoney(Math.abs(funding))}
              </span>{" "}
              {funding < 0 ? "paid" : funding > 0 ? "received" : ""}
            </span>
          </>
        )}
      </div>
      {draft?.failed && (
        <div className="mt-0.5 text-negative" role="alert">
          Could not save the run note (it can hold up to 4,000 characters). Your text is still here.{" "}
          <button type="button" onClick={() => void saveNote(draft.text)} className="underline cursor-pointer">Try again</button>
        </div>
      )}
      {used && fromDefault && (
        <div className="mt-0.5 flex items-center gap-1 text-warning" role="note" data-testid="run-header-default-data">
          <TriangleAlert size={11} aria-hidden="true" />
          This script has no Import, so it ran on the default dataset {fileName(used.source)} (from {fromDefault}).
        </div>
      )}
      {pinError && <div className="mt-0.5 text-negative" role="alert">{pinError}</div>}
    </div>
  );
}
