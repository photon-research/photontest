// frontend/src/components/results/RunGuidance.tsx
//
// Actionable guidance for the two unhappy run outcomes:
//  - a completed run that produced 0 trades (entry condition never matched), and
//  - a failed run (engine raised an error).
//
// We surface any engine warnings already captured in `run.logs` (level
// "warning") so the user sees, e.g., the "0 entry matches" warning instead of an
// empty table. When a Probe action is wired (X25), we offer a one-click "Probe"
// button (entry-signal match-rate) so the user can diagnose a never-matching
// condition without a full re-run; otherwise we reference the always-available
// Expression Reference and mention Probe as "coming soon" — never a dead link.
import { AlertTriangle, Info } from "lucide-react";
import type { RunLogEntry } from "@/types/run";
import { openDefaultDataSetting } from "@/api/settings";

// Errors about the run's data (none set, unknown, not found), as the engine and run_rts word them.
const DATA_ERROR = /unknown data source|no data source|names no data|default data|data file .*not found|no such file|does not exist|not found: .*\.(csv|parquet|pq)/i;

interface Props {
  kind: "empty" | "failed";
  logs: RunLogEntry[] | null;
  errorMessage?: string | null;
  /** X25: when set, render a one-click Probe button instead of "coming soon". */
  onProbe?: () => void;
  probing?: boolean;
  entrySignalMatches?: number | null;
  /** An authored RTS run: its message is run_rts's own text, shown as is with the
   *  run id under Details; no Probe (there is no portfolio config to probe). */
  rtsRunId?: string;
}

export default function RunGuidance({ kind, logs, errorMessage, onProbe, probing, entrySignalMatches, rtsRunId }: Props) {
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
    : entrySignalMatches != null && entrySignalMatches > 0
      ? "The backtest ran successfully and signals matched but no orders were filled or accepted."
      : "The backtest ran successfully but the entry condition never matched — so no positions were opened.";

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
              Check the entry condition: verify indicator names and thresholds against the Expression
              Reference. A condition that is too strict (or references a wrong indicator) often matches
              0 bars.
            </p>
          )}
          {/* X25: render a real Probe action when wired; otherwise no dead link. */}
          {dataError ? null : onProbe ? (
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
          ) : (
            <p className="mt-1 text-slate-500">One-click signal count (entry-signal match-rate) coming soon.</p>
          )}
        </div>
        )}
      </div>
    </div>
  );
}
