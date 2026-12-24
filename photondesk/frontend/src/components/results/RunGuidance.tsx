// What a run without results or without trades says: what happened, the engine's
// own warnings, and the next step.
import { AlertTriangle, Info } from "lucide-react";
import type { RunLogEntry } from "@/types/run";
import { openDefaultDataSetting } from "@/api/settings";

// Errors about the run's data (none set, unknown, not found), as the engine and run_rts word them.
const DATA_ERROR = /unknown data source|no data source|names no data|default data|data file .*not found|no such file|does not exist|not found: .*\.(csv|parquet|pq)/i;

interface Props {
  kind: "empty" | "failed";
  logs: RunLogEntry[] | null;
  errorMessage?: string | null;
  /** Counts how often a portfolio's entry condition is true. */
  onProbe?: () => void;
  /** Opens the Signal report of a script, where its conditions are read one by one. */
  onSignal?: () => void;
  probing?: boolean;
  entrySignalMatches?: number | null;
  /** An authored RTS run: its message is run_rts's own text, shown as is with the
   *  run id under Details; no Probe (there is no portfolio config to probe). */
  rtsRunId?: string;
}

export default function RunGuidance({ kind, logs, errorMessage, onProbe, onSignal, probing, entrySignalMatches, rtsRunId }: Props) {
  const warnings = (logs ?? []).filter((l) => l.level === "warning");
  const failed = kind === "failed";
  const dataError = failed && DATA_ERROR.test(errorMessage ?? "");
  // An RTS script with no data source of its own runs on the default data.
  const needsDefaultData = dataError && !!rtsRunId && /default data/i.test(errorMessage ?? "");

  const accent = failed ? "text-negative" : "text-amber-400";
  const ring = failed ? "border-negative/40 bg-negative/5" : "border-amber-800/60 bg-amber-950/30";

  const heading = failed ? "Run failed" : "Completed with 0 trades";
  const lead = failed
    ? rtsRunId ? "The script stopped before producing results." : "The backtest engine raised an error before producing results."
    : entrySignalMatches == null
      ? "No position was opened."
      : entrySignalMatches > 0
        ? `The entry conditions were true ${entrySignalMatches.toLocaleString()} ${entrySignalMatches === 1 ? "time" : "times"}, but no order was filled.`
        : "No entry condition was true on any bar of the test, so nothing was bought.";

  // Failed runs take over the whole panel (there is nothing else to show); the
  // 0-trades case renders as a compact banner above the still-usable tabs.
  const outer = failed
    ? "h-full overflow-y-auto flex items-start justify-center px-4 py-8"
    : "px-4 py-2 flex justify-center";

  return (
    <div className={outer}>
      <div className={`max-w-md w-full rounded-md border ${ring} px-4 py-3`}>
        <div className={`flex items-center gap-1.5 text-cozy font-semibold ${accent} mb-1`}>
          {failed ? <AlertTriangle size={13} aria-hidden="true" /> : <Info size={13} aria-hidden="true" />}
          {heading}
        </div>

        <p className="text-tiny text-slate-400 leading-relaxed">{lead}</p>

        {failed && errorMessage && (
          <pre className="mt-2 text-mini text-negative/80 whitespace-pre-wrap break-words bg-slate-950/50 rounded px-2 py-1.5 max-h-40 overflow-y-auto">
            {errorMessage}
          </pre>
        )}
        {failed && rtsRunId && (
          <details className="mt-1 text-mini text-slate-500">
            <summary className="cursor-pointer">Details</summary>
            <div className="mt-0.5 font-mono">run_id={rtsRunId}</div>
          </details>
        )}

        {warnings.length > 0 && (
          <div className="mt-2">
            <div className="text-mini font-semibold text-amber-400 mb-0.5">Engine warnings</div>
            <ul className="list-disc list-inside space-y-0.5">
              {warnings.map((w, i) => (
                <li key={i} className="text-mini text-amber-300 break-words">
                  {w.message}
                </li>
              ))}
            </ul>
          </div>
        )}

        {needsDefaultData && (
          <div className="mt-3 text-mini text-slate-500 leading-relaxed">
            <p>The script names no data (no Import, no DataFile) and no default data is set.</p>
            <button
              type="button"
              onClick={openDefaultDataSetting}
              className="mt-2 px-2 py-1 text-mini font-medium rounded border border-amber-500/70 bg-amber-900/30 text-amber-200 hover:bg-amber-900/50 cursor-pointer"
            >
              Set default data
            </button>
          </div>
        )}

        {!failed && rtsRunId && (
          <p className="mt-2 text-mini text-slate-400">
            {entrySignalMatches
              ? "Next: Trades, Refused entries shows the limit that turned an entry away, when the Test recorded them."
              : <>Next: {onSignal ? <button type="button" onClick={onSignal} className="text-indigo-300 underline cursor-pointer">open Signal</button> : "open Signal"} and pick the EntrySetup, or one of the items it reads, to see how often it is true.</>}
          </p>
        )}

        {!rtsRunId && (
        <div className="mt-3 text-mini text-slate-500 leading-relaxed">
          {failed && dataError ? (
            <p data-testid="run-guidance-data">
              The run could not read its data. Pick a data source in the data picker above the editor
              (or check that the file still exists), then re-run.
            </p>
          ) : failed ? (
            <p>
              Common causes: an unknown indicator name, a malformed expression, or unavailable data.
              Check your indicator names and thresholds against the Expression Reference, then re-run.
            </p>
          ) : (
            <p>
              Next: {entrySignalMatches ? "check the limits, the order prices and the cash" : "loosen one entry condition at a time"}
              {onProbe && !entrySignalMatches ? ", and count how often it is true" : ""}.
            </p>
          )}
          {!dataError && onProbe && (
            <button
              type="button"
              onClick={onProbe}
              disabled={probing}
              className={`mt-2 px-2 py-1 text-mini font-medium rounded border cursor-pointer ${
                probing
                  ? "border-slate-700 bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "border-slate-600 bg-slate-800 text-slate-200 hover:text-white hover:border-slate-500"
              }`}
            >
              {probing ? "Counting..." : "Count entry signals"}
            </button>
          )}
        </div>
        )}
      </div>
    </div>
  );
}
