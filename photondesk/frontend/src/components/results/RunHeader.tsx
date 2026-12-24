// The one line above a run's results: which run, its period and benchmark, and what it is compared with. "Details"
// opens everything else about the run (script, data, core, version, notes, files) and stays open until closed.

import { useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight, FileCode2, Pin, PinOff, TriangleAlert } from "lucide-react";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import { moneyCents } from "@/utils/metricFormat";
import { RunFiles } from "./RtsTablesView";
import RunIdentity from "./RunIdentity";
import SessionNotesField from "@/components/session/SessionNotesField";
import { saveRunNotes } from "@/stores/runCache";
import { baselineCaption, baselineTitle, type BaselineRef } from "@/utils/runBaseline";
import type { RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  sessionName?: string;
  /** The run the key numbers compare with (pinned baseline or previous run). */
  baseline?: BaselineRef | null;
  /** This run is the portfolio's pinned baseline. */
  isBaseline?: boolean;
  /** Missing for a run without key numbers (Optimize, Scan, Orders). */
  onPin?: (pin: boolean) => void;
  pinError?: string | null;
  /** Period and benchmark. */
  children?: ReactNode;
  /** Share and Export. */
  actions?: ReactNode;
  /** More about the portfolio, shown in Details: its runs, notes, log. */
  details?: ReactNode;
  warnings?: number;
}

const OPEN_KEY = "photondesk:run-details";

/** Whether Details is open, remembered per browser. */
function useDetailsOpen(): [boolean, () => void] {
  const [open, setOpen] = useState(() => {
    try { return window.localStorage.getItem(OPEN_KEY) === "1"; } catch { return false; }
  });
  const toggle = () => {
    setOpen(!open);
    try { window.localStorage.setItem(OPEN_KEY, open ? "0" : "1"); } catch { /* it still opens on this page */ }
  };
  return [open, toggle];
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

export default function RunHeader({ run, sessionName, baseline, isBaseline, onPin, pinError, children, actions, details, warnings = 0 }: Props) {
  const [open, toggle] = useDetailsOpen();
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

  const link = "inline-flex items-center gap-1 text-slate-400 hover:text-slate-200 cursor-pointer";

  return (
    <div className="flex-shrink-0 border-b border-slate-800 bg-slate-950 px-3 py-1 text-mini" data-testid="run-header">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span className="font-semibold text-slate-200">Run {run.run_number}</span>
        {children}
        <div className="ml-auto flex items-center gap-3">
          {isBaseline ? (
            <span className="rounded border border-amber-500/60 bg-amber-500/10 px-1.5 text-amber-300" data-testid="run-header-baseline">Baseline</span>
          ) : baseline && (
            <span className={baseline.pinned ? "text-amber-300" : "text-slate-500"} title={baselineTitle(baseline)} data-testid="run-header-compare">
              {baselineCaption(baseline)}
            </span>
          )}
          <button type="button" onClick={toggle} aria-expanded={open} className={link} data-testid="run-details-toggle"
            title="Other runs, notes, script, data, core and version of this run, its files and its log">
            {open ? <ChevronDown size={11} aria-hidden="true" /> : <ChevronRight size={11} aria-hidden="true" />}
            Details
            {warnings > 0 && <span className="text-warning">· {warnings} {warnings === 1 ? "warning" : "warnings"}</span>}
          </button>
          {actions}
        </div>
      </div>
      {open && (
        <div className="mt-1 space-y-1 border-t border-slate-800 py-1" data-testid="run-details">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-400">
            <button type="button" onClick={openScript} title="Open this script's portfolio" className={link}>
              <FileCode2 size={12} aria-hidden="true" />
              {name}
            </button>
            <button type="button" onClick={() => useRunHistoryStore.getState().viewSource({ sessionId: run.session_id, runId: run.id }, sessionName)}
              className={link} title="Show the script this run used, in the editor">
              Script of this run
            </button>
            {used && <span>{used.symbols} {used.symbols === 1 ? "symbol" : "symbols"}</span>}
            {bars !== null && <span>{bars.toLocaleString()} bars</span>}
            {run.duration_ms != null && <span title="Run time">{seconds(run.duration_ms)}</span>}
            {onPin && (
              <button type="button" onClick={() => onPin(!isBaseline)} className={link}
                title={isBaseline ? "Stop comparing other runs with this one" : "Compare every other run of this portfolio with this one"}>
                {isBaseline ? <PinOff size={11} aria-hidden="true" /> : <Pin size={11} aria-hidden="true" />}
                {isBaseline ? "Unpin" : "Pin as baseline"}
              </button>
            )}
            <SessionNotesField
              key={run.id}
              label="Run note"
              placeholder="Add a note to this run..."
              notes={draft?.text ?? run.notes ?? ""}
              onChange={(text) => void saveNote(text)}
            />
          </div>
          <div className="flex flex-wrap items-center gap-x-3 text-slate-500">
            {dataSource && (
              <span title={dataSource} data-testid="run-header-data">
                Data: <span className="text-slate-300">{fileName(dataSource)}</span>
                {used && ` (${used.rows.toLocaleString()} rows, ${shortBar(used.first_bar)} to ${shortBar(used.last_bar)})`}
              </span>
            )}
            {Object.entries(run.rts?.bindings ?? {}).map(([named, file]) => (
              <span key={named} data-testid="run-header-replaced">The script names {named}, read from <span className="text-slate-300">{file}</span></span>
            ))}
            {funding != null && (
              <span data-testid="run-header-funding" title="Settings Funding summed over all trades; the rates come from the data file">
                Funding:{" "}
                <span className={`font-mono ${funding < 0 ? "text-negative" : funding > 0 ? "text-positive" : "text-slate-300"}`}>
                  {funding > 0 ? "+" : funding < 0 ? "-" : ""}{moneyCents(Math.abs(funding))}
                </span>{" "}
                {funding < 0 ? "paid" : funding > 0 ? "received" : ""}
              </span>
            )}
          </div>
          <RunIdentity run={run} />
          {/* An Optimize, Scan or Orders run shows its files with its tables. */}
          {run.kind === "rts_test" && <RunFiles run={run} />}
          {details}
        </div>
      )}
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
