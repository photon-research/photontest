import { useState, useMemo, useCallback, useEffect, useRef } from "react";
import { useSweepStore } from "@/stores/sweepStore";
import { useSweepProgress } from "@/hooks/useSweepProgress";
import { metricLabel, metricPolarity } from "@/utils/metricFormat";
import type { SweepParam, SweepSearch, SweepStatus } from "@/types/sweep";

// Hard cap on resolved runs, mirroring the backend `_MAX_RUNS`.
const MAX_RUNS = 200;
const DEFAULT_MAX_RUNS = 50;

// Metrics offered as a sweep objective. These line up with the keys the backtest
// engine reports into every run's `metrics`, and with the columns the sweep
// results table sorts on (SweepHeader SORT_OPTIONS).
const OBJECTIVE_METRICS = ["Sharpe", "CAGR", "MaxDD", "Trades", "PctWins", "ProfitFactor"];

/**
 * Default optimization direction for a metric, derived from its polarity.
 * "lower is better" metrics (e.g. MaxDD) are minimized (ascending); everything
 * else is maximized (descending). Neutral metrics default to maximize.
 */
function defaultAscending(metric: string): boolean {
  return metricPolarity(metric) === "lower";
}

interface Props {
  sessionId: string;
  config: Record<string, unknown> | null;
  initiallyExpanded?: boolean;
  onSweepComplete?: (sweepId: string) => void;
}

function extractPaths(obj: unknown, prefix = ""): string[] {
  const paths: string[] = [];
  if (obj && typeof obj === "object" && !Array.isArray(obj)) {
    for (const [key, val] of Object.entries(obj as Record<string, unknown>)) {
      const fullPath = prefix ? `${prefix}.${key}` : key;
      if (val && typeof val === "object" && !Array.isArray(val)) {
        paths.push(...extractPaths(val, fullPath));
      } else if (Array.isArray(val)) {
        val.forEach((item, i) => {
          if (item && typeof item === "object") {
            paths.push(...extractPaths(item, `${fullPath}.${i}`));
          } else {
            paths.push(`${fullPath}.${i}`);
          }
        });
      } else {
        paths.push(fullPath);
      }
    }
  }
  return paths;
}

interface ParamRow {
  id: number;
  path: string;
  mode: "values" | "range";
  valuesText: string;
  rangeMin: string;
  rangeMax: string;
  rangeStep: string;
}

let rowIdCounter = 0;

function newRow(): ParamRow {
  return {
    id: ++rowIdCounter,
    path: "",
    mode: "values",
    valuesText: "",
    rangeMin: "",
    rangeMax: "",
    rangeStep: "",
  };
}

function rowToSweepParam(row: ParamRow): SweepParam | null {
  if (!row.path) return null;
  if (row.mode === "values") {
    const vals = row.valuesText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => {
        const n = Number(s);
        return isNaN(n) ? s : n;
      });
    if (vals.length < 2) return null;
    return { path: row.path, values: vals };
  } else {
    const min = parseFloat(row.rangeMin);
    const max = parseFloat(row.rangeMax);
    const step = parseFloat(row.rangeStep);
    if (isNaN(min) || isNaN(max) || isNaN(step) || step <= 0 || min >= max) return null;
    return { path: row.path, range: { min, max, step } };
  }
}

function computeTotalRuns(params: (SweepParam | null)[]): number {
  const valid = params.filter(Boolean) as SweepParam[];
  if (valid.length === 0) return 0;
  let total = 1;
  for (const p of valid) {
    if (p.values) {
      total *= p.values.length;
    } else if (p.range) {
      const count = Math.floor((p.range.max - p.range.min) / p.range.step) + 1;
      total *= Math.max(count, 0);
    }
  }
  return total;
}

export default function SweepCreator({ sessionId, config, initiallyExpanded = false, onSweepComplete }: Props) {
  const [expanded, setExpanded] = useState(initiallyExpanded);
  const [rows, setRows] = useState<ParamRow[]>(() => initiallyExpanded ? [newRow()] : []);
  const rootRef = useRef<HTMLDivElement>(null);
  const [sweepError, setSweepError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [objective, setObjective] = useState("Sharpe");
  const [sortAscending, setSortAscending] = useState(() => defaultAscending("Sharpe"));
  // L8: search strategy. "grid" = full Cartesian (default); "random"/"coarse"
  // sample a capped subset so a large parameter space is still tractable.
  const [search, setSearch] = useState<SweepSearch>("grid");
  const [maxRunsText, setMaxRunsText] = useState(String(DEFAULT_MAX_RUNS));

  const { activeSweeps, createSweep, cancelSweep } = useSweepStore();
  const activeSweep = activeSweeps[sessionId];
  const sweepRunning = activeSweep?.status === "pending" || activeSweep?.status === "running";
  const progressEvent = useSweepProgress(sessionId, sweepRunning ? activeSweep?.id ?? null : null);

  useEffect(() => {
    if (expanded) rootRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [expanded]);

  // Fire completion side effects once, when a sweep watched here goes from
  // running to finished (not cancelled): notify the optional callback AND
  // broadcast a global event so the command palette (X11) can refresh the
  // active session's reachable sweeps.
  const watchedRef = useRef<{ id: string; running: boolean } | null>(null);
  useEffect(() => {
    const prev = watchedRef.current;
    const sweepId = activeSweep?.id;
    watchedRef.current = sweepId ? { id: sweepId, running: sweepRunning } : null;
    if (!sweepId || !prev || prev.id !== sweepId || !prev.running) return;
    if (sweepRunning || activeSweep?.status === "cancelled") return;
    onSweepComplete?.(sweepId);
    window.dispatchEvent(
      new CustomEvent("photondesk:sweep-completed", {
        detail: { sessionId, sweepId },
      }),
    );
  }, [sweepRunning, activeSweep?.id, activeSweep?.status, sessionId, onSweepComplete]);

  const availablePaths = useMemo(() => (config ? extractPaths(config) : []), [config]);

  const sweepParams = useMemo(() => rows.map(rowToSweepParam), [rows]);
  // Full grid size (Cartesian product of all valid params).
  const gridRuns = useMemo(() => computeTotalRuns(sweepParams), [sweepParams]);
  const validParams = sweepParams.filter(Boolean) as SweepParam[];

  const maxRuns = useMemo(() => {
    const n = parseInt(maxRunsText, 10);
    return Number.isFinite(n) ? n : 0;
  }, [maxRunsText]);

  // Runs that will actually execute. Grid runs the whole product; random/coarse
  // run min(grid, max_runs).
  const resolvedRuns = useMemo(() => {
    if (gridRuns === 0) return 0;
    if (search === "grid") return gridRuns;
    return Math.min(gridRuns, maxRuns);
  }, [search, gridRuns, maxRuns]);

  // Guidance when a full grid would exceed the cap: nudge toward random/coarse
  // sampling instead of dead-ending the user (L8).
  const gridTooBig = gridRuns > MAX_RUNS;
  const comboGuidance =
    search === "grid" && gridTooBig
      ? `${gridRuns} combinations exceed the ${MAX_RUNS}-run limit. Switch to Random or Coarse search to sample a subset.`
      : null;

  const maxRunsValid =
    search === "grid" || (maxRuns >= 2 && maxRuns <= MAX_RUNS);
  const canStart =
    validParams.length > 0 &&
    gridRuns >= 2 &&
    resolvedRuns >= 2 &&
    resolvedRuns <= MAX_RUNS &&
    maxRunsValid &&
    !sweepRunning &&
    !submitting;

  const handleAddRow = useCallback(() => {
    setRows((prev) => [...prev, newRow()]);
  }, []);

  const handleRemoveRow = useCallback((id: number) => {
    setRows((prev) => prev.filter((r) => r.id !== id));
  }, []);

  const handleUpdateRow = useCallback((id: number, updates: Partial<ParamRow>) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, ...updates } : r)));
  }, []);

  // Changing the objective resets the direction to the metric's polarity default
  // (Sharpe -> maximize, MaxDD -> minimize); the user can still flip it after.
  const handleObjectiveChange = useCallback((metric: string) => {
    setObjective(metric);
    setSortAscending(defaultAscending(metric));
  }, []);

  const handleStart = useCallback(async () => {
    if (!canStart) return;
    setSweepError(null);
    setSubmitting(true);
    try {
      await createSweep(sessionId, {
        params: validParams,
        sort_by: objective,
        sort_ascending: sortAscending,
        search,
        // Only meaningful for random/coarse; harmless on grid (backend ignores).
        ...(search !== "grid"
          ? {
              max_runs: maxRuns,
              // A fresh seed per launch makes a random sweep reproducible after
              // the fact (it's persisted in the spec) yet varied across launches.
              ...(search === "random" ? { seed: Date.now() % 1_000_000 } : {}),
            }
          : {}),
      });
    } catch (e) {
      setSweepError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [canStart, sessionId, validParams, createSweep, objective, sortAscending, search, maxRuns]);

  const handleCancel = useCallback(async () => {
    if (!activeSweep) return;
    try {
      await cancelSweep(sessionId, activeSweep.id);
    } catch {
      // ignore
    }
  }, [sessionId, activeSweep, cancelSweep]);

  if (sweepRunning && activeSweep) {
    const pct = activeSweep.total_runs > 0
      ? Math.round(((activeSweep.completed_runs + activeSweep.failed_runs) / activeSweep.total_runs) * 100)
      : 0;

    return (
      <div className="border border-slate-700 rounded px-3 py-2 mt-2 bg-slate-900/50" data-testid="sweep-creator" data-sweep-state="progress">
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-tiny font-semibold text-slate-300">Parameter Sweep</span>
          <button
            onClick={handleCancel}
            className="text-micro px-2 py-0.5 rounded border border-red-800 text-red-400 hover:bg-red-900/30 cursor-pointer"
          >
            Cancel
          </button>
        </div>
        <div className="w-full bg-slate-800 rounded-full h-1.5 mb-1">
          <div className="bg-indigo-500 h-1.5 rounded-full transition-all" style={{ width: `${pct}%` }} />
        </div>
        <div className="text-mini text-slate-500">
          Run {activeSweep.completed_runs + activeSweep.failed_runs} of {activeSweep.total_runs} ({pct}%)
        </div>
        {progressEvent?.type === "run_started" && progressEvent.params && (
          <div className="text-micro text-slate-500 mt-0.5">
            Running: {Object.entries(progressEvent.params).map(([k, v]) => `${k.split(".").pop()}=${v}`).join(", ")}
          </div>
        )}
      </div>
    );
  }

  return (
    <div ref={rootRef} className="mt-2" data-testid="sweep-creator">
      <button
        onClick={() => {
          setExpanded(!expanded);
          if (!expanded && rows.length === 0) handleAddRow();
        }}
        className="text-tiny text-slate-400 hover:text-slate-200 cursor-pointer flex items-center gap-1"
      >
        <span className={`transition-transform ${expanded ? "rotate-90" : ""}`}>&#9654;</span>
        Parameter Sweep
      </button>

      {expanded && (
        <div className="border border-slate-700 rounded px-3 py-2 mt-1 bg-slate-900/50">
          {rows.map((row) => (
            <div key={row.id} className="flex items-center gap-1.5 mb-1.5">
              <select
                value={row.path}
                onChange={(e) => handleUpdateRow(row.id, { path: e.target.value })}
                className="flex-1 bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300"
              >
                <option value="">Select parameter...</option>
                {availablePaths.map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
              <label className="text-micro text-slate-500 flex items-center gap-0.5">
                <input
                  type="checkbox"
                  checked={row.mode === "range"}
                  onChange={(e) => handleUpdateRow(row.id, { mode: e.target.checked ? "range" : "values" })}
                  className="w-3 h-3"
                />
                Range
              </label>
              {row.mode === "values" ? (
                <input
                  type="text"
                  placeholder="3, 5, 10"
                  value={row.valuesText}
                  onChange={(e) => handleUpdateRow(row.id, { valuesText: e.target.value })}
                  className="flex-1 bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300"
                />
              ) : (
                <div className="flex gap-1 flex-1">
                  <input type="number" placeholder="Min" value={row.rangeMin}
                    onChange={(e) => handleUpdateRow(row.id, { rangeMin: e.target.value })}
                    className="w-16 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                  <input type="number" placeholder="Max" value={row.rangeMax}
                    onChange={(e) => handleUpdateRow(row.id, { rangeMax: e.target.value })}
                    className="w-16 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                  <input type="number" placeholder="Step" value={row.rangeStep}
                    onChange={(e) => handleUpdateRow(row.id, { rangeStep: e.target.value })}
                    className="w-16 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                </div>
              )}
              <button onClick={() => handleRemoveRow(row.id)}
                className="text-slate-500 hover:text-red-400 text-tiny cursor-pointer">&times;</button>
            </div>
          ))}
          <div className="flex items-center gap-1.5 mt-2 pt-1.5 border-t border-slate-800">
            <label htmlFor="sweep-objective" className="text-micro text-slate-500">Objective</label>
            <select
              id="sweep-objective"
              aria-label="Objective metric"
              value={objective}
              onChange={(e) => handleObjectiveChange(e.target.value)}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300"
            >
              {OBJECTIVE_METRICS.map((m) => (
                <option key={m} value={m}>{metricLabel(m)}</option>
              ))}
            </select>
            <select
              aria-label="Objective direction"
              value={sortAscending ? "min" : "max"}
              onChange={(e) => setSortAscending(e.target.value === "min")}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300"
            >
              <option value="max">Maximize</option>
              <option value="min">Minimize</option>
            </select>
            <span className="text-micro text-slate-500">best run picked by this</span>
          </div>
          <div className="flex items-center gap-1.5 mt-1.5">
            <label htmlFor="sweep-search" className="text-micro text-slate-500">Search</label>
            <select
              id="sweep-search"
              aria-label="Search mode"
              value={search}
              onChange={(e) => setSearch(e.target.value as SweepSearch)}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300"
            >
              <option value="grid">Grid (all)</option>
              <option value="random">Random</option>
              <option value="coarse">Coarse</option>
            </select>
            {search !== "grid" && (
              <>
                <label htmlFor="sweep-max-runs" className="text-micro text-slate-500">Max runs</label>
                <input
                  id="sweep-max-runs"
                  aria-label="Max runs"
                  type="number"
                  min={2}
                  max={MAX_RUNS}
                  value={maxRunsText}
                  onChange={(e) => setMaxRunsText(e.target.value)}
                  className="w-16 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300"
                />
              </>
            )}
            <span className="text-micro text-slate-500">
              {search === "random"
                ? "sample combos at random"
                : search === "coarse"
                  ? "evenly subsample the grid"
                  : "run every combination"}
            </span>
          </div>
          {comboGuidance && (
            <div data-testid="sweep-combo-guidance" className="text-mini text-amber-400 mt-1.5">
              {comboGuidance}
            </div>
          )}
          <div className="flex items-center justify-between mt-1.5">
            <button onClick={handleAddRow}
              className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer">+ Add Parameter</button>
            <div className="flex items-center gap-2">
              {gridRuns > 0 && (
                <span className={`text-mini ${comboGuidance ? "text-amber-400" : "text-slate-500"}`}>
                  {search === "grid"
                    ? `${gridRuns} runs`
                    : `${resolvedRuns} of ${gridRuns} runs`}
                </span>
              )}
              <button onClick={handleStart} disabled={!canStart}
                className="px-2.5 py-0.5 text-mini rounded bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer">
                {submitting ? "Starting..." : "Start Sweep"}
              </button>
            </div>
          </div>
          {sweepError && <div className="text-mini text-red-400 mt-1">{sweepError}</div>}
        </div>
      )}
    </div>
  );
}
