import { useCallback, useEffect, useMemo, useState } from "react";
import { TriangleAlert } from "lucide-react";
import type { RunSummary } from "@/types/run";
import { baselineRunId, useResultsViewStore } from "@/stores/resultsViewStore";
import { pctFromFraction, pctRaw } from "@/utils/metricFormat";
import { relativeTime } from "@/utils/relativeTime";

interface Props {
  runs: RunSummary[];
  activeRunId: string | null;
  onSelectRun: (runId: string) => void;
}

export default function RunHistoryStrip({ runs, activeRunId, onSelectRun }: Props) {
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const baselineId = useResultsViewStore((s) => baselineRunId(s, runs[0]?.session_id, runs));

  // Keyboard cycling: focus the strip then use Arrow keys (or vim j/k) to move
  // the active run forward/backward through display order. Clamps at the ends
  // (no wrap). With no active run, the first key picks the first/last run.
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const isNext = e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "j" || e.key === "l";
      const isPrev = e.key === "ArrowLeft" || e.key === "ArrowUp" || e.key === "k" || e.key === "h";
      if (!isNext && !isPrev) return;
      if (runs.length === 0) return;
      e.preventDefault();
      const currentIndex = runs.findIndex((r) => r.id === activeRunId);
      let nextIndex: number;
      if (currentIndex === -1) {
        nextIndex = isNext ? 0 : runs.length - 1;
      } else {
        nextIndex = isNext ? currentIndex + 1 : currentIndex - 1;
      }
      if (nextIndex < 0 || nextIndex >= runs.length) return; // clamp, no wrap
      const target = runs[nextIndex];
      if (target.id !== activeRunId) onSelectRun(target.id);
    },
    [runs, activeRunId, onSelectRun],
  );

  useEffect(() => {
    setSelectedRunIds((current) => current.filter((runId) => runs.some((run) => run.id === runId)));
  }, [runs]);

  const completedRuns = useMemo(() => runs.filter((r) => r.status === "completed"), [runs]);
  const selectedCount = selectedRunIds.length;
  const allSelected = completedRuns.length > 1 && completedRuns.every((r) => selectedRunIds.includes(r.id));
  const selectedSessionId = useMemo(() => {
    const selectedRun = runs.find((run) => run.id === selectedRunIds[0]);
    return selectedRun?.session_id ?? runs[0]?.session_id ?? null;
  }, [runs, selectedRunIds]);

  const toggleCompareSelection = (runId: string) => {
    const run = runs.find((entry) => entry.id === runId);
    if (!run || run.status !== "completed") return;
    setSelectedRunIds((current) =>
      current.includes(runId) ? current.filter((v) => v !== runId) : [...current, runId],
    );
  };

  const handleSelectAll = () => {
    if (allSelected) {
      setSelectedRunIds([]);
    } else {
      setSelectedRunIds(completedRuns.map((r) => r.id));
    }
  };

  const handleCompare = () => {
    if (!selectedSessionId || selectedRunIds.length < 2) return;
    window.dispatchEvent(new CustomEvent("photondesk:compare-runs", {
      detail: { sessionId: selectedSessionId, selectedRunIds },
    }));
  };

  if (runs.length === 0) return null;

  return (
    <div
      data-testid="run-history-strip"
      role="listbox"
      aria-label="Run history"
      tabIndex={0}
      onKeyDown={handleKeyDown}
      className="h-[26px] flex items-center gap-1 px-3 border-y border-slate-800 bg-slate-950 overflow-x-auto flex-shrink-0 outline-none focus-visible:ring-1 focus-visible:ring-indigo-500/60"
    >
      <span className="text-mini text-slate-500 mr-1 flex-shrink-0">Runs:</span>
      {runs.map((run) => {
        const isFailed = run.status === "failed";
        const isActive = run.id === activeRunId;
        const isSelected = !isFailed && selectedRunIds.includes(run.id);
        return (
          <button
            key={run.id}
            data-run-id={run.id}
            role="option"
            aria-selected={isActive}
            aria-pressed={isSelected}
            tabIndex={-1}
            title={[
              `Run #${run.run_number}${run.id === baselineId ? " (baseline)" : ""}`,
              run.label,
              run.status === "completed"
                ? [
                    run.cagr != null && `CAGR ${pctFromFraction(run.cagr)}`,
                    run.max_dd != null && `DD ${pctRaw(run.max_dd)}`,
                    run.sharpe != null && `Sharpe ${run.sharpe.toFixed(2)}`,
                    run.trades != null && `${run.trades} trades`,
                  ].filter(Boolean).join(" · ")
                : null,
              relativeTime(run.created_at),
              run.notes,
            ].filter(Boolean).join("\n")}
            onClick={(e) => {
              if (e.shiftKey) {
                toggleCompareSelection(run.id);
              } else {
                onSelectRun(run.id);
              }
            }}
            className={`
              flex-shrink-0 px-2 py-0.5 rounded text-mini font-mono
              transition-colors cursor-pointer
              ${isFailed
                ? "bg-red-950 text-red-400 border border-red-900"
              : "bg-slate-900 text-slate-400 border border-slate-800 hover:border-slate-700"
              }
              ${isActive ? "ring-1 ring-indigo-500 border-indigo-500" : ""}
              ${isSelected ? "bg-indigo-950/80 border-indigo-500 text-indigo-200" : ""}
            `}
          >
            <span className="font-semibold">#{run.run_number}</span>
            {run.source_kind === "agent" && (
              <span className="ml-1 text-sky-300" data-testid="strip-agent-badge" title="An external agent ran this">A</span>
            )}
            {run.id === baselineId && (
              <span className="ml-1 text-amber-300" data-testid="strip-baseline-badge" aria-label="baseline">B</span>
            )}
            {run.label && (
              <span className="ml-1 inline-block max-w-[140px] truncate align-bottom text-indigo-300">{run.label}</span>
            )}
            {run.notes && <span className="ml-0.5 text-slate-500" aria-label="has notes">✎</span>}
            {run.sharpe != null && !isFailed && (
              <span className="ml-1 text-slate-500">
                S:{run.sharpe.toFixed(2)}
              </span>
            )}
            {run.warning_count > 0 && !isFailed && (
              <span
                className="ml-1 text-amber-400 inline-flex items-center gap-0.5"
                title={`${run.warning_count} warning${run.warning_count === 1 ? "" : "s"}`}
              >
                <TriangleAlert size={10} aria-hidden="true" />
                {run.warning_count}
              </span>
            )}
            {isFailed && <span className="ml-1">failed</span>}
          </button>
        );
      })}
      {completedRuns.length > 1 && (
        <button
          type="button"
          onClick={handleSelectAll}
          className="flex-shrink-0 rounded border border-slate-700 px-1.5 py-0.5 text-mini text-slate-400 hover:border-slate-500 hover:text-slate-200 cursor-pointer"
        >
          {allSelected ? "None" : "All"}
        </button>
      )}
      <button
        type="button"
        onClick={handleCompare}
        disabled={selectedCount < 2}
        className="flex-shrink-0 rounded border border-slate-700 px-2 py-0.5 text-mini font-medium text-slate-300 hover:border-indigo-500/70 hover:text-white disabled:cursor-not-allowed disabled:border-slate-800 disabled:text-slate-500 cursor-pointer"
      >
        Compare ({selectedCount})
      </button>
      <span className="text-mini text-slate-500 ml-1 flex-shrink-0">
        {selectedCount === 0 ? "Shift+click to compare" : null}
      </span>
    </div>
  );
}
