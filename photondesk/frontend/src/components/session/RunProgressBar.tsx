import { useState, useEffect } from "react";
import type { RunProgress } from "@/hooks/useRunProgress";

interface Props extends RunProgress {
  logsExpanded: boolean;
  onToggleLogs: () => void;
  warnCount: number;
  /** When set and the run is still in flight, renders a Cancel button. */
  onCancel?: () => void;
}

function formatElapsed(ms: number): string {
  const s = Math.floor(ms / 1000);
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m ${s % 60}s`;
}

export default function RunProgressBar({
  phase, percent, message, done, error, cancelled, startedAt,
  logs, logsExpanded, onToggleLogs, warnCount, onCancel,
}: Props) {
  const [elapsed, setElapsed] = useState<number | null>(null);

  useEffect(() => {
    if (!startedAt || done) {
      if (startedAt) setElapsed(Date.now() - startedAt);
      return;
    }
    setElapsed(Date.now() - startedAt);
    const id = setInterval(() => setElapsed(Date.now() - startedAt), 1000);
    return () => clearInterval(id);
  }, [startedAt, done]);

  if (!phase) return null;

  const displayText = error
    ? error
    : cancelled
      ? "Run cancelled"
      : message
        ? `${message}  ${Math.round(percent)}%`
        : `${phase} ${Math.round(percent)}%`;

  const hasLogs = logs.length > 0;
  const showCancel = !!onCancel && !done;

  // One slim row (G5): a 2px bar along the top edge, then phase, message,
  // percent and the live run timer, with Cancel and the log toggle.
  return (
    <div className="relative px-3 py-1 border-b border-slate-800 bg-slate-900/50" data-testid="run-progress">
      <div
        role="progressbar"
        aria-valuenow={percent}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="Run progress"
        className="absolute inset-x-0 top-0 h-0.5 bg-slate-800 overflow-hidden"
      >
        <div
          className={`h-full transition-all duration-300 ${
            error ? "bg-red-500" : cancelled ? "bg-slate-500" : done ? "bg-green-500" : "bg-indigo-500"
          }`}
          style={{ width: `${cancelled ? 100 : percent}%` }}
        />
      </div>
      <div className="flex items-center gap-2 text-mini">
        {!done && (
          <span className="inline-block h-1.5 w-1.5 flex-shrink-0 rounded-full bg-indigo-400 animate-pulse" aria-hidden="true" />
        )}
        {!done && message && (
          <span className="flex-shrink-0 uppercase tracking-wider text-micro text-slate-500" data-testid="run-phase">{phase}</span>
        )}
        <span className={`min-w-0 flex-1 break-words ${error ? "text-red-400" : "text-slate-400"}`}>
          {displayText}
        </span>
        <span className={`tabular-nums ${error ? "text-red-400" : "text-slate-400"}`} title="Run time" data-testid="run-timer">
          {elapsed != null ? formatElapsed(elapsed) : ""}
        </span>
        {warnCount > 0 && (
          <span className="px-1.5 rounded bg-amber-900/50 text-amber-400 font-medium">
            {warnCount} {warnCount === 1 ? "warning" : "warnings"}
          </span>
        )}
        {showCancel && (
          <button
            type="button"
            onClick={onCancel}
            className="px-1.5 rounded text-red-400 hover:text-red-300 hover:bg-slate-800 cursor-pointer"
          >
            Cancel
          </button>
        )}
        {hasLogs && (
          <button
            type="button"
            onClick={onToggleLogs}
            className="px-1.5 rounded text-slate-500 hover:text-slate-300 hover:bg-slate-800 cursor-pointer"
          >
            {logsExpanded ? "Hide Logs" : "Show Logs"}
          </button>
        )}
      </div>
    </div>
  );
}
