// A portfolio's Runs sub-tab: its run history on the left (labels, headline
// metrics, shortlist star, script, diff, restore, delete, saved comparisons) and
// the comparison workbench scoped to this portfolio's runs.

import { useEffect, useState } from "react";
import { FileCode2, GitCompareArrows, Pin, RotateCcw } from "lucide-react";
import Workbench from "../compare/Workbench";
import RunList, { runBatch, type RunListEntry } from "../compare/RunList";
import SavedComparisons from "../compare/SavedComparisons";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { deleteRun, promoteRun } from "@/api/runs";
import { getScope, sessionScope, useCompareStore } from "@/stores/compareStore";
import { useCorrections } from "@/hooks/useCorrections";
import { restoreVersion, useRunHistoryStore } from "@/stores/runHistoryStore";
import { baselineRunId, useResultsViewStore } from "@/stores/resultsViewStore";
import { hasCurve, type RunSummary } from "@/types/run";

interface Props {
  sessionId: string;
  sessionName?: string;
  runs: RunSummary[];
  onDeleteRun?: (runId: string) => void;
  /** Shown above the workbench table, e.g. a run-in-progress line. */
  notice?: React.ReactNode;
  /** Focus this run's row in the workbench when `focusSignal` changes. */
  focusRunId?: string | null;
  focusSignal?: number;
}

const DEFAULT_SELECTED = 5;

export default function RunsCompareTab({ sessionId, sessionName = "Run", runs, onDeleteRun, notice, focusRunId, focusSignal }: Props) {
  const scope = sessionScope(sessionId);
  const setRuns = useCompareStore((s) => s.setRuns);
  const [favorites, setFavorites] = useState<Record<string, boolean>>({});
  const [restoreTarget, setRestoreTarget] = useState<RunListEntry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const baselineId = useResultsViewStore((s) => baselineRunId(s, sessionId, runs));
  const corrections = useCorrections(sessionId, runs.length);
  // The workbench shows the pinned baseline (its own saved selection may name another run).
  useEffect(() => {
    if (!baselineId) return;
    const scopeState = getScope(useCompareStore.getState(), scope);
    if (scopeState.baselineRunId !== baselineId && scopeState.runs.some((r) => r.runId === baselineId)) {
      useCompareStore.getState().setBaseline(scope, baselineId);
    }
  }, [baselineId, scope]);
  // Default selection: the latest five runs. After a run, SessionTab lands the
  // new run here next to the previous versions.
  useEffect(() => {
    if (getScope(useCompareStore.getState(), scope).runs.length > 0) return;
    const latest = runs
      .filter(hasCurve)
      .sort((a, b) => b.run_number - a.run_number)
      .slice(0, DEFAULT_SELECTED);
    if (latest.length > 0) setRuns(scope, latest.map((r) => ({ sessionId, runId: r.id })));
  }, [runs, scope, sessionId, setRuns]);

  const newestFirst = [...runs].sort((a, b) => b.run_number - a.run_number);
  const entries: RunListEntry[] = newestFirst.map((r) => ({
    runId: r.id,
    sessionId: r.session_id,
    runNumber: r.run_number,
    status: r.status,
    label: r.label,
    sharpe: r.sharpe,
    cagr: r.cagr,
    maxDd: r.max_dd,
    trades: r.trades,
    createdAt: r.created_at,
    isBaseline: r.id === baselineId,
    fromAgent: r.source_kind === "agent",
    daysAside: r.shows_days_set_aside,
    corrected: corrections[r.id]?.said.join(" "),
    favorite: favorites[r.id] ?? r.favorite ?? false,
    batch: runBatch(r),
  }));

  /** The completed run before this one, for "what changed". */
  const previousRunId = (entry: RunListEntry): string | null =>
    newestFirst.find((r) => r.run_number < entry.runNumber && r.status === "completed")?.id ?? null;

  const handleDelete = async (entry: RunListEntry) => {
    try {
      await deleteRun(sessionId, entry.runId);
      useCompareStore.getState().removeRun(scope, entry.runId);
      onDeleteRun?.(entry.runId);
    } catch {
      setError(`Could not delete run #${entry.runNumber}`);
    }
  };

  const handleFavorite = async (entry: RunListEntry) => {
    const next = !entry.favorite;
    setFavorites((current) => ({ ...current, [entry.runId]: next }));
    try {
      await promoteRun(sessionId, entry.runId, { favorite: next });
    } catch {
      setFavorites((current) => ({ ...current, [entry.runId]: !next }));
    }
  };

  const handlePin = (entry: RunListEntry) => {
    useResultsViewStore.getState().setBaseline(sessionId, entry.isBaseline ? null : entry.runId).then(() => setError(null)).catch(() => setError(`Could not change the baseline to run #${entry.runNumber}`));
  };

  const handleRestore = async () => {
    const target = restoreTarget;
    setRestoreTarget(null);
    if (!target) return;
    try {
      await restoreVersion({ sessionId, runId: target.runId });
      setError(null);
    } catch {
      setError(`Could not restore run #${target.runNumber}`);
    }
  };

  const action = "text-slate-500 hover:text-indigo-300 cursor-pointer disabled:text-slate-800 disabled:cursor-default";
  const renderActions = (entry: RunListEntry) => {
    const previous = previousRunId(entry);
    return (
      <>
        <button
          type="button"
          className={action}
          title="Open this run's script in the editor"
          aria-label={`Open the script of run ${entry.runNumber}`}
          onClick={() => useRunHistoryStore.getState().viewSource({ sessionId, runId: entry.runId }, sessionName)}
        >
          <FileCode2 size={11} aria-hidden="true" />
        </button>
        <button
          type="button"
          className={action}
          disabled={!previous}
          title="What changed since the previous run"
          aria-label={`What changed in run ${entry.runNumber}`}
          onClick={() => previous && useRunHistoryStore.getState().openDiff(previous, entry.runId)}
        >
          <GitCompareArrows size={11} aria-hidden="true" />
        </button>
        {entry.status === "completed" && (
          <button
            type="button"
            className={entry.isBaseline ? "text-amber-300 hover:text-slate-300 cursor-pointer" : action}
            title={entry.isBaseline ? "Unpin the baseline" : "Pin as baseline: other runs show their change against this one"}
            aria-label={`${entry.isBaseline ? "Unpin" : "Pin"} run ${entry.runNumber} as baseline`}
            onClick={() => handlePin(entry)}
          >
            <Pin size={11} aria-hidden="true" />
          </button>
        )}
        <button
          type="button"
          className={action}
          title="Restore this version"
          aria-label={`Restore run ${entry.runNumber}`}
          onClick={() => setRestoreTarget(entry)}
        >
          <RotateCcw size={11} aria-hidden="true" />
        </button>
      </>
    );
  };

  if (runs.every((r) => r.status !== "completed")) {
    return (
      <div className="h-full flex items-center justify-center">
        <span className="text-tiny text-slate-500">Run multiple backtests to compare them here</span>
      </div>
    );
  }

  return (
    <div className="h-full flex min-h-0" data-testid="runs-compare-tab">
      <aside className="w-[270px] flex-shrink-0 border-r border-slate-800 overflow-y-auto" aria-label="Runs of this portfolio">
        <SavedComparisons scope={scope} sessionId={sessionId} />
        <h4 className="px-3 pt-2 pb-0.5 text-micro font-semibold uppercase tracking-wider text-slate-500">Run history</h4>
        {error && <div className="px-3 text-mini text-red-400">{error}</div>}
        <RunList
          scope={scope}
          entries={entries}
          ariaLabel="Runs of this portfolio"
          showMetrics
          renderActions={renderActions}
          onToggleFavorite={(e) => void handleFavorite(e)}
          onDelete={(e) => void handleDelete(e)}
        />
      </aside>
      <div className="flex-1 min-w-0 min-h-0">
        <Workbench scope={scope} sessionName={() => sessionName} notice={notice} focusRunId={focusRunId} focusSignal={focusSignal} />
      </div>
      <ConfirmDialog
        open={restoreTarget !== null}
        title={`Restore run #${restoreTarget?.runNumber ?? ""}?`}
        message="The portfolio's script and settings become the ones this run used. Edits that were never run are replaced."
        confirmLabel="Restore"
        onConfirm={() => void handleRestore()}
        onCancel={() => setRestoreTarget(null)}
      />
    </div>
  );
}
