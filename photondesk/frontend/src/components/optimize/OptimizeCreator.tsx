import { useState, useMemo, useCallback, useEffect, useRef } from "react";
import { useOptimizeStore } from "@/stores/optimizeStore";
import type { OptimizeParam, OptimizeMethod, OptimizeSpec, WalkForwardOptimizeSpec } from "@/types/optimize";
import { OPTIMIZE_OBJECTIVES, objectiveDirection } from "@/utils/optimizeObjectives";

// Objectives offered in the launcher. Mirrors OptimizeTab's config rail; each
// resolves to a REAL core metric key and carries its select direction (R1.7).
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

// Identical row->param mapping to OptimizeTab so a spec built here resolves the
// same way once the tab opens. Paths are free-text per §4.a target routing
// ("engine.<opt>" | "strategy.<id>.<var>" | dot-path).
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

export type OptimizeRunMode = "single" | "walk_forward";

interface Props {
  sessionId: string;
  config: Record<string, unknown> | null;
  initiallyExpanded?: boolean;
  /** When this changes (an open request), the launcher expands in `requestedRunMode`. */
  openSignal?: number;
  requestedRunMode?: OptimizeRunMode;
}

/**
 * Launcher for the Research/Optimize workspace (§6), adapted from
 * `SweepCreator`. It builds an `OptimizeSpec`, creates the optimization, and
 * dispatches `photondesk:open-optimize` so the AppShell listener opens the
 * `OptimizeTab` — the entry point a fresh (zero-optimization) session needs to
 * start its first optimization. Auto-expands on the scoped
 * `photondesk:new-optimization` event (sidebar action / command palette).
 */
export default function OptimizeCreator({ sessionId, openSignal, requestedRunMode, initiallyExpanded = false }: Props) {
  const [expanded, setExpanded] = useState(initiallyExpanded);
  const [rows, setRows] = useState<ParamRow[]>(() => initiallyExpanded ? [newRow()] : []);
  const rootRef = useRef<HTMLDivElement>(null);
  const [objective, setObjective] = useState("sharpe");
  const [runMode, setRunMode] = useState<"single" | "walk_forward">("single");
  const [method, setMethod] = useState<OptimizeMethod>("grid");
  const [nIter, setNIter] = useState("50");
  const [workers, setWorkers] = useState("");
  const [seed, setSeed] = useState("");
  const [overfitGate, setOverfitGate] = useState(true);
  const [nWindows, setNWindows] = useState(3);
  const [anchored, setAnchored] = useState(true);
  const [warmupBars, setWarmupBars] = useState(60);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const createOptimization = useOptimizeStore((s) => s.createOptimization);
  const createWalkForwardOptimization = useOptimizeStore((s) => s.createWalkForwardOptimization);

  useEffect(() => {
    if (expanded) rootRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [expanded]);

  const ensureExpanded = useCallback(() => {
    setExpanded(true);
    setRows((prev) => (prev.length === 0 ? [newRow()] : prev));
  }, []);

  // An open request (e.g. Analysis > Walk-forward > "Re-optimize each window")
  // arrives before this component mounts, so it comes in as props.
  useEffect(() => {
    if (!openSignal) return;
    ensureExpanded();
    if (requestedRunMode) setRunMode(requestedRunMode);
  }, [openSignal]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleExpanded = useCallback(() => {
    setExpanded((prev) => {
      if (!prev) setRows((r) => (r.length === 0 ? [newRow()] : r));
      return !prev;
    });
  }, []);

  // Open from a scoped event so the sidebar action / command palette can launch
  // this for the active session without prop-threading through the FlexLayout
  // tab tree (mirrors the Template Gallery / Data Explorer event pattern).
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string }>).detail;
      if (detail?.sessionId === sessionId) ensureExpanded();
    };
    window.addEventListener("photondesk:new-optimization", handler);
    return () => window.removeEventListener("photondesk:new-optimization", handler);
  }, [sessionId, ensureExpanded]);

  const params = useMemo(() => rows.map(rowToParam).filter(Boolean) as OptimizeParam[], [rows]);
  const canStart = params.length > 0 && !submitting;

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
      let opt;
      if (runMode === "walk_forward") {
        const spec: WalkForwardOptimizeSpec = {
          params,
          objective,
          direction: objectiveDirection(objective),
          method,
          n_windows: nWindows,
          anchored,
          warmup_bars: warmupBars,
          capture_candidate_oos: overfitGate,
          ...(method !== "grid" ? { n_iter: parseInt(nIter, 10) || undefined } : {}),
          ...(seed.trim() ? { seed: parseInt(seed, 10) } : {}),
        };
        opt = await createWalkForwardOptimization(sessionId, spec);
      } else {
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
        opt = await createOptimization(sessionId, spec);
      }
      // Hand off to the AppShell listener, which opens the OptimizeTab keyed by
      // the freshly-created optimization id.
      window.dispatchEvent(
        new CustomEvent("photondesk:open-optimize", {
          detail: { sessionId, optimizationId: opt.id },
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [canStart, params, objective, runMode, method, overfitGate, nIter, workers, seed,
    nWindows, anchored, warmupBars, createOptimization, createWalkForwardOptimization, sessionId]);

  return (
    <div ref={rootRef} className="mt-2" data-testid="optimize-creator">
      <button
        onClick={toggleExpanded}
        className="text-tiny text-slate-400 hover:text-slate-200 cursor-pointer flex items-center gap-1"
      >
        <span className={`transition-transform ${expanded ? "rotate-90" : ""}`}>&#9654;</span>
        Research / Optimize
      </button>

      {expanded && (
        <div className="border border-slate-700 rounded px-3 py-2 mt-1 bg-slate-900/50">
          <div className="text-micro text-slate-500 mb-1.5">
            Unified optimizer over strategy + engine params with an overfitting gate (DSR/PBO).
          </div>
          <label className="flex items-center justify-between text-micro text-slate-500 mb-2">
            Evaluation
            <select aria-label="Evaluation mode" value={runMode}
              onChange={(e) => setRunMode(e.target.value as "single" | "walk_forward")}
              className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300">
              <option value="single">Single-sample search</option>
              <option value="walk_forward">True walk-forward</option>
            </select>
          </label>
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

          <div className="space-y-1.5 mt-2 pt-1.5 border-t border-slate-800">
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
            {runMode === "single" && <label className="flex items-center justify-between text-micro text-slate-500">
              Workers
              <input type="number" aria-label="Workers" min={1} placeholder="auto" value={workers} onChange={(e) => setWorkers(e.target.value)}
                className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
            </label>}
            <label className="flex items-center justify-between text-micro text-slate-500">
              Seed
              <input type="number" aria-label="Seed" placeholder="0" value={seed} onChange={(e) => setSeed(e.target.value)}
                className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
            </label>
            <label className="flex items-center gap-1.5 text-micro text-slate-500">
              <input type="checkbox" aria-label="Overfitting gate" checked={overfitGate} onChange={(e) => setOverfitGate(e.target.checked)} className="w-3 h-3" />
              {runMode === "walk_forward" ? "Capture candidate OOS gate" : "Overfitting gate"}
            </label>
            {runMode === "walk_forward" && (
              <>
                <label className="flex items-center justify-between text-micro text-slate-500">
                  Windows
                  <input type="number" aria-label="Walk-forward windows" min={2} value={nWindows}
                    onChange={(e) => setNWindows(Math.max(2, Number(e.target.value)))}
                    className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                </label>
                <label className="flex items-center justify-between text-micro text-slate-500">
                  Warmup bars
                  <input type="number" aria-label="Warmup bars" min={0} value={warmupBars}
                    onChange={(e) => setWarmupBars(Math.max(0, Number(e.target.value)))}
                    className="w-20 bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300" />
                </label>
                <label className="flex items-center gap-1.5 text-micro text-slate-500">
                  <input type="checkbox" aria-label="Anchored windows" checked={anchored}
                    onChange={(e) => setAnchored(e.target.checked)} className="w-3 h-3" />
                  Anchored (expanding training window)
                </label>
              </>
            )}
          </div>

          <div className="flex items-center justify-between mt-2 pt-1.5 border-t border-slate-800">
            <button onClick={handleAddRow} className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer">
              + Add Parameter
            </button>
            <button onClick={handleStart} disabled={!canStart}
              className="px-2.5 py-0.5 text-mini rounded bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer">
              {submitting ? "Starting…" : runMode === "walk_forward" ? "Start Walk-Forward" : "Start Optimization"}
            </button>
          </div>
          {error && <div className="text-mini text-red-400 mt-1">{error}</div>}
        </div>
      )}
    </div>
  );
}
