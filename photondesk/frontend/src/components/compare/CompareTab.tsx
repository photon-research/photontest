// Global Compare tab: run browser (portfolios, recent runs, shortlist, saved
// comparisons) on the left, the comparison workbench on the right. Replaces the
// former Compare tab and the Recent Runs tab (one surface, Phase 1).

import { useCallback, useEffect, useMemo, useState } from "react";
import { Star } from "lucide-react";
import Workbench from "./Workbench";
import RunList, { runBatch, type RunListEntry } from "./RunList";
import SavedComparisons from "./SavedComparisons";
import { listSessions } from "@/api/sessions";
import { listRuns, listRecentRuns, promoteRun } from "@/api/runs";
import { GLOBAL_SCOPE, getScope, useCompareStore } from "@/stores/compareStore";
import { useSessionStore } from "@/stores/sessionStore";
import { isBaselineRun, useResultsViewStore } from "@/stores/resultsViewStore";
import { hasCurve } from "@/types/run";
import type { SessionSummary } from "@/types/session";

const RECENT = "__recent__";

interface Props {
  /** Seed an empty selection with this portfolio's latest runs. */
  initialSessionId?: string;
}

function openSession(entry: RunListEntry, name: string) {
  window.dispatchEvent(
    new CustomEvent("photondesk:open-session", {
      detail: { sessionId: entry.sessionId, name, runId: entry.runId },
    }),
  );
}

export default function CompareTab({ initialSessionId }: Props) {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [browse, setBrowse] = useState<string>(initialSessionId ?? RECENT);
  const [entries, setEntries] = useState<(RunListEntry & { tags?: string[] })[]>([]);
  const [filter, setFilter] = useState("");
  const [shortlistOnly, setShortlistOnly] = useState(false);
  // "This script": only the runs of the portfolio last opened.
  const [thisScriptOnly, setThisScriptOnly] = useState(false);
  const activeSessionId = useSessionStore((s) => s.activeSessionId);
  const scriptFilter = thisScriptOnly && activeSessionId ? activeSessionId : null;
  const viewState = useResultsViewStore();
  const [recentSort, setRecentSort] = useState("created_at");
  const [reloadTick, setReloadTick] = useState(0);
  const setRuns = useCompareStore((s) => s.setRuns);

  const sessionName = useCallback(
    (sessionId: string) => sessions.find((s) => s.id === sessionId)?.name ?? "Untitled",
    [sessions],
  );

  useEffect(() => {
    listSessions().then(setSessions).catch(() => {});
  }, [reloadTick]);

  // New runs anywhere refresh the browser lists.
  useEffect(() => {
    const handler = () => setReloadTick((t) => t + 1);
    window.addEventListener("photondesk:run-completed", handler);
    return () => window.removeEventListener("photondesk:run-completed", handler);
  }, []);

  // Seed an empty selection from the anchor portfolio (palette "Compare").
  useEffect(() => {
    if (!initialSessionId || getScope(useCompareStore.getState(), GLOBAL_SCOPE).runs.length > 0) return;
    listRuns(initialSessionId)
      .then((runs) => {
        const latest = runs
          .filter(hasCurve)
          .sort((a, b) => b.run_number - a.run_number)
          .slice(0, 5);
        if (getScope(useCompareStore.getState(), GLOBAL_SCOPE).runs.length === 0) {
          setRuns(GLOBAL_SCOPE, latest.map((r) => ({ sessionId: initialSessionId, runId: r.id })));
        }
      })
      .catch(() => {});
  }, [initialSessionId, setRuns]);

  useEffect(() => {
    let cancelled = false;
    const load = browse === RECENT
      ? listRecentRuns({
          limit: 60,
          sort: recentSort,
          order: recentSort === "max_dd" ? "asc" : "desc",
          status: "completed",
          // Sweep and optimization runs stay behind their batch (per portfolio).
          standalone: true,
          ...(shortlistOnly ? { favorite: true } : {}),
          ...(scriptFilter ? { session_id: scriptFilter } : {}),
        }).then((page) =>
          page.items.map((r): RunListEntry & { tags?: string[] } => ({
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
            tags: r.tags,
            fromAgent: r.source_kind === "agent",
            favorite: r.favorite,
            sessionName: r.session_name ?? "Untitled",
          })),
        )
      : listRuns(browse).then((runs) =>
          runs
            .filter((r) => !shortlistOnly || r.favorite)
            .sort((a, b) => b.run_number - a.run_number)
            .map((r): RunListEntry & { tags?: string[] } => ({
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
              tags: r.tags,
              fromAgent: r.source_kind === "agent",
              favorite: r.favorite,
              batch: runBatch(r),
            })),
        );
    load.then((next) => { if (!cancelled) setEntries(next); }).catch(() => { if (!cancelled) setEntries([]); });
    return () => { cancelled = true; };
  }, [browse, shortlistOnly, recentSort, reloadTick, scriptFilter]);

  const visibleSessions = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return sessions
      .filter((s) => s.run_count > 0)
      .filter((s) => !q || (s.name ?? "").toLowerCase().includes(q));
  }, [sessions, filter]);

  const handleFavorite = async (entry: RunListEntry) => {
    try {
      await promoteRun(entry.sessionId, entry.runId, { favorite: !entry.favorite });
      setEntries((current) => current.map((e) => (e.runId === entry.runId ? { ...e, favorite: !e.favorite } : e)));
    } catch {
      // keep the list unchanged
    }
  };

  const navItem = (active: boolean) =>
    `flex w-full items-center justify-between rounded px-2 py-1 text-left text-tiny cursor-pointer ${
      active ? "bg-slate-800 text-slate-100" : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
    }`;

  return (
    <div className="h-full flex min-h-0 bg-slate-950" data-testid="compare-tab">
      <aside className="w-[270px] flex-shrink-0 border-r border-slate-800 flex flex-col min-h-0" aria-label="Run browser">
        <div className="px-3 pt-2 pb-1.5 space-y-1.5 border-b border-slate-800">
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter portfolios…"
            aria-label="Filter portfolios"
            className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-tiny text-slate-200 placeholder:text-slate-500 focus:border-indigo-500/70 focus:outline-none"
          />
          <button
            type="button"
            aria-pressed={shortlistOnly}
            onClick={() => setShortlistOnly((v) => !v)}
            className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-mini cursor-pointer ${
              shortlistOnly ? "border-amber-500/70 bg-amber-500/10 text-amber-300" : "border-slate-700 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Star size={10} fill={shortlistOnly ? "currentColor" : "none"} aria-hidden="true" /> Shortlist only
          </button>
          {browse === RECENT && activeSessionId && (
            <button
              type="button"
              aria-pressed={thisScriptOnly}
              onClick={() => setThisScriptOnly((v) => !v)}
              title={`Only the runs of ${sessionName(activeSessionId)}`}
              className={`ml-1.5 inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-mini cursor-pointer ${
                thisScriptOnly ? "border-indigo-500/70 bg-indigo-500/10 text-indigo-200" : "border-slate-700 text-slate-400 hover:text-slate-200"
              }`}
            >
              This script
            </button>
          )}
        </div>
        <div className="flex-1 min-h-0 overflow-y-auto">
          <h4 className="px-3 pt-2 pb-0.5 text-micro font-semibold uppercase tracking-wider text-slate-500">Scripts</h4>
          <nav className="px-1.5" aria-label="Scripts">
            <button type="button" className={navItem(browse === RECENT)} onClick={() => setBrowse(RECENT)}>
              <span>Recent runs (all)</span>
            </button>
            {visibleSessions.map((s) => (
              <button key={s.id} type="button" className={navItem(browse === s.id)} onClick={() => setBrowse(s.id)}>
                <span className="truncate">{s.name ?? "Untitled"}</span>
                <span className="ml-2 font-mono text-mini text-slate-500">{s.run_count}</span>
              </button>
            ))}
          </nav>
          <div className="flex items-center justify-between px-3 pt-3 pb-0.5">
            <h4 className="text-micro font-semibold uppercase tracking-wider text-slate-500 truncate">
              Runs · {browse === RECENT ? "all portfolios" : sessionName(browse)}
            </h4>
            {browse === RECENT && (
              <select
                aria-label="Sort recent runs"
                value={recentSort}
                onChange={(e) => setRecentSort(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-1 py-0 text-mini text-slate-300"
              >
                <option value="created_at">Newest</option>
                <option value="sharpe">Best Sharpe</option>
                <option value="cagr">Best per year</option>
                <option value="max_dd">Smallest fall</option>
                <option value="profit_factor">Best PF</option>
              </select>
            )}
          </div>
          <RunList
            scope={GLOBAL_SCOPE}
            entries={entries.map((e) => ({ ...e, isBaseline: isBaselineRun(viewState, e.sessionId, e.runId, e.tags) }))}
            ariaLabel="Runs"
            showMetrics
            onToggleFavorite={(e) => void handleFavorite(e)}
            onOpen={(e) => openSession(e, e.sessionName ?? sessionName(e.sessionId))}
          />
          <SavedComparisons scope={GLOBAL_SCOPE} />
          <p className="px-3 pb-3 text-mini text-slate-500">
            Tick runs from any portfolio (up to 12). Double-click a run to open its portfolio.
          </p>
        </div>
      </aside>
      <div className="flex-1 min-w-0 min-h-0">
        <Workbench
          scope={GLOBAL_SCOPE}
          sessionName={sessionName}
          emptyHint="Tick runs on the left to compare them"
        />
      </div>
    </div>
  );
}
