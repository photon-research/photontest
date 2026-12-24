import { useEffect, useMemo, useState, useCallback, useRef } from "react";
import { fixed } from "@/utils/metricFormat";
import { useOptimizeStore } from "@/stores/optimizeStore";
import { useOptimizeProgress } from "@/hooks/useOptimizeProgress";
import OverfitGateCard from "./OverfitGateCard";
import SensitivityHeatmap from "./SensitivityHeatmap";
import ExperimentLeaderboard from "./ExperimentLeaderboard";
import WFEquityChart from "@/components/results/WFEquityChart";
import WFWindowsTable from "@/components/results/WFWindowsTable";
import WFOStabilityPanel from "./WFOStabilityPanel";
import type { OptimizeDirection, OptimizeParam, OptimizeMethod, OptimizeSpec, OptimizeStatus } from "@/types/optimize";
import { wfoWindowsToTable } from "@/utils/wfo";
import { OPTIMIZE_OBJECTIVES, objectiveDirection } from "@/utils/optimizeObjectives";

// Objectives offered in the config rail. Each resolves to a REAL core metric key and
// carries the direction the optimizer should select under (R1.7).
const OBJECTIVES = OPTIMIZE_OBJECTIVES.map((o) => o.value);

// Search methods (§4.a P1): grid / random plus the genetic & bayesian searchers.
const METHODS: { value: OptimizeMethod; label: string }[] = [
  { value: "grid", label: "Grid (all)" },
  { value: "random", label: "Random" },
  { value: "genetic", label: "Genetic" },
  { value: "bayesian", label: "Bayesian" },
];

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
  return { id: ++rowIdCounter, path: "", mode: "values", valuesText: "", rangeMin: "", rangeMax: "", rangeStep: "" };
}

function rowToParam(row: ParamRow): OptimizeParam | null {
  if (!row.path) return null;
  if (row.mode === "values") {
    const vals = row.valuesText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => {
        const n = Number(s);
        return Number.isNaN(n) ? s : n;
      });
    if (vals.length < 2) return null;
    return { path: row.path, values: vals };
  }
  const min = parseFloat(row.rangeMin);
  const max = parseFloat(row.rangeMax);
  const step = parseFloat(row.rangeStep);
  if (Number.isNaN(min) || Number.isNaN(max) || Number.isNaN(step) || step <= 0 || min >= max) return null;
  return { path: row.path, range: { min, max, step } };
}

interface Props {
  sessionId: string;
  optimizationId: string;
}

/**
 * Research / Optimize workspace (§6): a left config rail (param-space builder,
 * objective, method, workers, seed, overfit-gate toggle) and a results area
 * composing the overfitting-gate card, sensitivity surface, trials leaderboard
 * (PAIRED IS/OOS columns, §5.1), and a walk-forward panel.
 */
export function OptimizeTab({ sessionId, optimizationId }: Props) {
  const detail = useOptimizeStore((s) => s.details[optimizationId]);
  const active = useOptimizeStore((s) => s.active[sessionId]);
  const fetchDetail = useOptimizeStore((s) => s.fetchDetail);
  const createOptimization = useOptimizeStore((s) => s.createOptimization);
  const cancel = useOptimizeStore((s) => s.cancel);
  const resume = useOptimizeStore((s) => s.resume);
  const updateProgress = useOptimizeStore((s) => s.updateProgress);

  // Prefer the persisted detail; fall back to the live `active` record so a
  // running optimization shows progress before its first detail fetch.
  const opt = detail ?? (active?.id === optimizationId ? active : undefined);

  // Config-rail state.
  const [rows, setRows] = useState<ParamRow[]>([newRow()]);
  const [objective, setObjective] = useState("sharpe");
  const [method, setMethod] = useState<OptimizeMethod>("grid");
  const [nIter, setNIter] = useState("50");
  const [workers, setWorkers] = useState("");
  const [seed, setSeed] = useState("");
  const [overfitGate, setOverfitGate] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const running = opt?.status === "pending" || opt?.status === "running";
  const storedSpec = opt?.spec as {
    method?: unknown;
    search_method?: unknown;
    capture_candidate_oos?: unknown;
  } | undefined;
  const storedMethod = storedSpec?.method;
  const resumable =
    (opt?.status === "failed" || opt?.status === "interrupted") &&
    (
      storedMethod === "grid" ||
      storedMethod === "random" ||
      (
        storedMethod === "wfo" &&
        (storedSpec?.search_method === "grid" || storedSpec?.search_method === "random") &&
        storedSpec?.capture_candidate_oos !== true
      )
    );
  // A reconnect re-reads the detail: a finish missed while the socket was down
  // would otherwise leave the tab "running".
  const progress = useOptimizeProgress(running ? optimizationId : null, () => {
    fetchDetail(sessionId, optimizationId).catch(() => {});
  });

  // On first mount (and id change) pull the persisted detail. Swallow fetch
  // errors here — a transient load failure shouldn't crash the tab (the store
  // keeps any prior detail), and the progress stream re-fetches on completion.
  useEffect(() => {
    if (sessionId && optimizationId) {
      fetchDetail(sessionId, optimizationId).catch(() => {});
    }
  }, [sessionId, optimizationId, fetchDetail]);

  // Stream progress into the active record, then re-fetch the detail on
  // terminal events so the leaderboard / gate populate.
  const lastTerminalRef = useRef<string | null>(null);
  useEffect(() => {
    if (!progress) return;
    if (progress.optimization_id !== optimizationId) return;
    updateProgress(sessionId, optimizationId, {
      ...(progress.completed_trials !== undefined ? { completed_trials: progress.completed_trials } : {}),
      ...(progress.total_trials !== undefined ? { total_trials: progress.total_trials } : {}),
      ...(progress.failed_trials !== undefined ? { failed_trials: progress.failed_trials } : {}),
      ...(progress.status !== undefined ? { status: progress.status as OptimizeStatus } : {}),
    });
    const terminal =
      progress.type === "optimization_completed" ||
      progress.type === "optimization_failed" ||
      progress.type === "optimization_cancelled";
    if (terminal && lastTerminalRef.current !== optimizationId) {
      lastTerminalRef.current = optimizationId;
      void fetchDetail(sessionId, optimizationId);
    }
  }, [progress, sessionId, optimizationId, updateProgress, fetchDetail]);

  const params = useMemo(() => rows.map(rowToParam).filter(Boolean) as OptimizeParam[], [rows]);
  const canStart = params.length > 0 && !running && !submitting;

  const handleAddRow = useCallback(() => setRows((p) => [...p, newRow()]), []);
  const handleRemoveRow = useCallback((id: number) => setRows((p) => p.filter((r) => r.id !== id)), []);
  const handleUpdateRow = useCallback(
    (id: number, updates: Partial<ParamRow>) => setRows((p) => p.map((r) => (r.id === id ? { ...r, ...updates } : r))),
    [],
  );

  const handleStart = useCallback(async () => {
    if (!canStart) return;
    setError(null);
    setSubmitting(true);
    try {
      const spec: OptimizeSpec = {
        params,
        objective,
        direction: objectiveDirection(objective),
        method,
        overfit_gate: overfitGate,
        ...(method !== "grid" ? { n_iter: parseInt(nIter, 10) || undefined } : {}),
        ...(workers.trim() ? { n_workers: parseInt(workers, 10) || null } : {}),
        ...(seed.trim() ? { seed: parseInt(seed, 10) } : {}),
      };
      await createOptimization(sessionId, spec);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [canStart, params, objective, method, overfitGate, nIter, workers, seed, createOptimization, sessionId]);

  const handleCancel = useCallback(async () => {
    if (!opt) return;
    try {
      await cancel(sessionId, optimizationId);
    } catch {
      // ignore
    }
  }, [opt, cancel, sessionId, optimizationId]);

  const handleResume = useCallback(async () => {
    if (!resumable) return;
    setError(null);
    setSubmitting(true);
    try {
      await resume(sessionId, optimizationId);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [resumable, resume, sessionId, optimizationId]);

  // Walk-forward artifacts, if the optimizer produced a per-window WFO surface. The
  // backend carries the true-WFO payload on `OptimizationOut.wfo` (P1.18); normalize its
  // windows into the flat table shape the shared WF components render. `wf` is undefined
  // for plain (non-WFO) optimizations.
  const wf = opt?.wfo ?? null;
  const wfWindows = useMemo(() => wfoWindowsToTable(wf?.windows), [wf]);
  const wfEquity = wf?.oos_equity ?? null;
  const hasWfo = !!wf;

  const trials = opt?.trial_summaries ?? [];
  // Objective direction the backend optimized under (defaults to "max"). A "min"
  // objective (e.g. max_drawdown) means the best trial has the LOWEST score.
  const direction: OptimizeDirection =
    (opt?.spec as { direction?: unknown } | undefined)?.direction === "min" ? "min" : "max";
  const bestTrialId = useMemo(() => {
    if (trials.length === 0) return null;
    // The leaderboard ranks by objective; the chosen point is the best-objective
    // trial in the optimizer's direction (the backend's best_run_id is a run id,
    // not a trial id). For "min" a lower score wins; for "max" a higher one.
    const worst = direction === "min" ? Infinity : -Infinity;
    const better = (a: number, b: number) => (direction === "min" ? a < b : a > b);
    let best = trials[0];
    for (const t of trials) {
      if (better(t.objective ?? worst, best.objective ?? worst)) best = t;
    }
    return best.trial_id;
  }, [trials, direction]);

  return (
    <div className="h-full flex bg-slate-950" data-testid="optimize-tab">
      {/* Left config rail */}
      <div className="w-72 shrink-0 border-r border-slate-800 overflow-y-auto p-3 space-y-3">
        <div>
          <h3 className="text-tiny font-semibold text-slate-300 mb-1">Parameter Space</h3>
          {rows.map((row) => (
            <div key={row.id} className="flex flex-col gap-1 mb-1.5 border border-slate-800 rounded px-2 py-1.5">
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  aria-label="Parameter path"
                  placeholder="engine.max_positions"
                  value={row.path}
                  onChange={(e) => handleUpdateRow(row.id, { path: e.target.value })}
                  className="flex-1 bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300"
                />
                <button onClick={() => handleRemoveRow(row.id)} className="text-slate-500 hover:text-red-400 text-tiny cursor-pointer">
                  &times;
                </button>
              </div>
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
                  aria-label="Parameter values"
                  placeholder="3, 5, 10"
                  value={row.valuesText}
                  onChange={(e) => handleUpdateRow(row.id, { valuesText: e.target.value })}
                  className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300"
                />
              ) : (
                <div className="flex gap-1">
                  <input type="number" aria-label="Min" placeholder="Min" value={row.rangeMin}
                    onChange={(e) => handleUpdateRow(row.id, { rangeMin: e.target.value })}
                    className="w-1/3 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                  <input type="number" aria-label="Max" placeholder="Max" value={row.rangeMax}
                    onChange={(e) => handleUpdateRow(row.id, { rangeMax: e.target.value })}
                    className="w-1/3 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                  <input type="number" aria-label="Step" placeholder="Step" value={row.rangeStep}
                    onChange={(e) => handleUpdateRow(row.id, { rangeStep: e.target.value })}
                    className="w-1/3 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                </div>
              )}
            </div>
          ))}
          <button onClick={handleAddRow} className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer">
            + Add Parameter
          </button>
        </div>

        <div className="space-y-1.5">
          <label className="flex items-center justify-between text-micro text-slate-500">
            Objective
            <select aria-label="Objective" value={objective} onChange={(e) => setObjective(e.target.value)}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300">
              {OBJECTIVES.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </label>
          <label className="flex items-center justify-between text-micro text-slate-500">
            Method
            <select aria-label="Method" value={method} onChange={(e) => setMethod(e.target.value as OptimizeMethod)}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300">
              {METHODS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
            </select>
          </label>
          {method !== "grid" && (
            <label className="flex items-center justify-between text-micro text-slate-500">
              Iterations
              <input type="number" aria-label="Iterations" min={1} value={nIter} onChange={(e) => setNIter(e.target.value)}
                className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
            </label>
          )}
          <label className="flex items-center justify-between text-micro text-slate-500">
            Workers
            <input type="number" aria-label="Workers" min={1} placeholder="auto" value={workers} onChange={(e) => setWorkers(e.target.value)}
              className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
          </label>
          <label className="flex items-center justify-between text-micro text-slate-500">
            Seed
            <input type="number" aria-label="Seed" placeholder="random" value={seed} onChange={(e) => setSeed(e.target.value)}
              className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
          </label>
          <label className="flex items-center gap-1.5 text-micro text-slate-500">
            <input type="checkbox" aria-label="Overfitting gate" checked={overfitGate} onChange={(e) => setOverfitGate(e.target.checked)} className="w-3 h-3" />
            Overfitting gate
          </label>
        </div>

        {running ? (
          <button onClick={handleCancel}
            className="w-full px-2.5 py-1 text-mini rounded border border-red-800 text-red-400 hover:bg-red-900/30 cursor-pointer">
            Cancel
          </button>
        ) : resumable ? (
          <button onClick={handleResume} disabled={submitting}
            className="w-full px-2.5 py-1 text-mini rounded bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer">
            {submitting ? "Resuming…" : "Resume Optimization"}
          </button>
        ) : (
          <button onClick={handleStart} disabled={!canStart}
            className="w-full px-2.5 py-1 text-mini rounded bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer">
            {submitting ? "Starting…" : "Start Optimization"}
          </button>
        )}
        {error && <div className="text-mini text-red-400">{error}</div>}
        {opt && (
          <div className="text-micro text-slate-500">
            {opt.status} — {opt.completed_trials ?? 0}/{opt.total_trials ?? 0} trials
            {(opt.failed_trials ?? 0) > 0 ? ` (${opt.failed_trials} failed)` : ""}
          </div>
        )}
      </div>

      {/* Results area */}
      <div className="flex-1 min-w-0 overflow-y-auto p-3 space-y-3">
        {!opt ? (
          <div className="h-full flex items-center justify-center text-slate-500 text-sm">
            Configure a parameter space and start an optimization.
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
              <OverfitGateCard overfit={opt.overfit} />
              <div className="border border-slate-800 rounded-lg bg-slate-900/50">
                <SensitivityHeatmap trials={trials} objectiveLabel={objective} bestTrialId={bestTrialId} direction={direction} />
              </div>
            </div>

            <div className="border border-slate-800 rounded-lg p-2 bg-slate-900/40">
              <h4 className="text-tiny font-semibold text-slate-300 mb-1.5 px-1">Trials Leaderboard</h4>
              <ExperimentLeaderboard trials={trials} bestRunId={opt.best_run_id} direction={direction} />
            </div>

            {hasWfo && (
              <div className="border border-slate-800 rounded-lg p-3 bg-slate-900/40 space-y-3">
                <div className="flex items-baseline justify-between">
                  <h4 className="text-tiny font-semibold text-slate-300">Walk-Forward</h4>
                  {wf?.wfe_mean != null && (
                    <span className="text-mini text-slate-500">
                      Mean WFE <span className="text-slate-300 font-mono">{fixed(wf.wfe_mean, 2)}</span>
                    </span>
                  )}
                </div>
                <div className="rounded border border-slate-800 bg-slate-950/40 px-2.5 py-2 text-mini text-slate-400">
                  <span className="font-medium text-slate-300">Independent-window diagnostic.</span>{" "}
                  Each winner is warmed and scored independently; prior holdings, cash, orders, and
                  winner-switching costs are not carried between windows.
                  {wf?.aggregate_status === "hypothetical_independent_window_index" && (
                    <span>{" "}The chart is a hypothetical independent-window index, not a deployable adaptive strategy track record.</span>
                  )}
                </div>
                {wf?.aggregate_reason ? (
                  <div className="rounded border border-amber-900/60 bg-amber-950/20 px-2.5 py-2 text-mini text-amber-300">
                    {wf.aggregate_reason}
                  </div>
                ) : (
                  <WFEquityChart
                    oosEquity={wfEquity}
                    fullSampleEquity={null}
                    windows={wfWindows}
                    oosLabel="Hypothetical independent-window index"
                  />
                )}
                {wf?.stability && <WFOStabilityPanel stability={wf.stability} />}
                <WFWindowsTable windows={wfWindows} />
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default OptimizeTab;
