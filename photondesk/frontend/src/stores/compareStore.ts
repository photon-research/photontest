// Comparison workbench state (Phase 1).
//
// Selections are kept per scope: "global" for the Compare tab and
// "session:<id>" for a portfolio's Runs sub-tab. Selections are plain state,
// not a one-shot hand-off, so opening Compare from Recent Runs or the run strip
// cannot lose runs to a double-mounted effect (B4). Column choice, period and
// chart modes are one preference shared by every workbench.

import { create } from "zustand";
import { deltaE } from "@/utils/colorDistance";
import { persist } from "zustand/middleware";
import { SERIES_PALETTE } from "@/constants/seriesPalette";
import { DEFAULT_COLUMNS, DEFAULT_STRATEGY_COLUMNS } from "@/utils/metricRegistry";
import type { PeriodFreq, StatsPeriod } from "@/types/compare";
import type { ComparisonState } from "@/types/runHistory";

/** A run identified together with the session it belongs to. */
export interface CompareRunRef {
  sessionId: string;
  runId: string;
}

export const MAX_COMPARE_RUNS = 12;
export const GLOBAL_SCOPE = "global";
export const sessionScope = (sessionId: string): string => `session:${sessionId}`;

export type EquityMode = "cumulative" | "log" | "drawdown" | "exposure";
export const EQUITY_MODES: EquityMode[] = ["cumulative", "log", "drawdown", "exposure"];
export type ValueMode = "values" | "delta";
/** Workbench rows: one per run, or one per strategy of each run. */
export type RowMode = "runs" | "strategies";
export type StrategyEquityMode = "stacked" | "normalized" | "drawdown" | "exposure" | "multiples";
export const STRATEGY_EQUITY_MODES: StrategyEquityMode[] = ["stacked", "normalized", "drawdown", "exposure", "multiples"];

/** The right-hand chart panel of the workbench and the strategy drill-down. */
export type SidePanelKind = "periods" | "metric" | "scatter";
export interface SidePanelState {
  open: boolean;
  kind: SidePanelKind;
  /** Metric of the metric-bars chart. */
  metric: string;
  /** Scatter axes and point size. */
  x: string;
  y: string;
  size: string;
}

export const DEFAULT_SIDE_PANEL: SidePanelState = {
  open: true,
  kind: "periods",
  metric: "Sharpe",
  x: "Volatility",
  y: "CAGR",
  size: "Expectancy",
};

export interface ScopeState {
  runs: CompareRunRef[];
  baselineRunId: string | null;
  /** Runs kept in the table but hidden from the charts (Space). */
  hidden: string[];
  /** IS/OOS split date (YYYY-MM-DD); null means the default split. */
  splitDate: string | null;
  /** Custom period window (YYYY-MM-DD, inclusive); null means open-ended. */
  customStart?: string | null;
  customEnd?: string | null;
}

const EMPTY_SCOPE: ScopeState = { runs: [], baselineRunId: null, hidden: [], splitDate: null, customStart: null, customEnd: null };

interface CompareState {
  scopes: Record<string, ScopeState>;
  columns: string[];
  period: StatsPeriod;
  valueMode: ValueMode;
  equityMode: EquityMode;
  periodFreq: PeriodFreq;
  /** Fixed palette index per run id, so a run keeps its colour everywhere. */
  runColors: Record<string, number>;
  rowMode: RowMode;
  strategyColumns: string[];
  strategyEquityMode: StrategyEquityMode;
  /** Fixed palette index per strategy name, so a strategy keeps its colour everywhere. */
  strategyColors: Record<string, number>;
  sidePanel: SidePanelState;
  /** Metric kept as the first column and as the chart panel's metric. */
  pinnedMetric: string | null;
  /** Replace a scope's selection (trimmed to MAX_COMPARE_RUNS). */
  setRuns: (scope: string, runs: CompareRunRef[]) => void;
  /** Add or remove one run; returns false when the run limit blocks an add. */
  toggleRun: (scope: string, run: CompareRunRef) => boolean;
  removeRun: (scope: string, runId: string) => void;
  /**
   * After a run in the edit-run loop: show the latest versions of the portfolio
   * (`recent`, newest first, the new run included) and keep the baseline. With no
   * baseline yet, the version before the new run becomes the baseline.
   */
  landRun: (scope: string, recent: CompareRunRef[]) => void;
  /** Restore a saved comparison into a scope (selection and view). */
  applyComparison: (scope: string, state: ComparisonState) => void;
  /** The scope's selection and the current view, for saving under a name. */
  captureComparison: (scope: string) => ComparisonState;
  setBaseline: (scope: string, runId: string | null) => void;
  toggleHidden: (scope: string, runId: string) => void;
  setSplitDate: (scope: string, splitDate: string | null) => void;
  setCustomRange: (scope: string, start: string | null, end: string | null) => void;
  /** Pin a metric (null unpins); the chart panel shows it as its bar metric and scatter Y. */
  setPinnedMetric: (key: string | null) => void;
  setColumns: (columns: string[]) => void;
  setPeriod: (period: StatsPeriod) => void;
  setValueMode: (mode: ValueMode) => void;
  setEquityMode: (mode: EquityMode) => void;
  setPeriodFreq: (freq: PeriodFreq) => void;
  setRowMode: (mode: RowMode) => void;
  setStrategyColumns: (columns: string[]) => void;
  setStrategyEquityMode: (mode: StrategyEquityMode) => void;
  /** Give strategies not seen before a colour slot. */
  assignStrategyColors: (names: string[]) => void;
  setSidePanel: (patch: Partial<SidePanelState>) => void;
}

export function getScope(state: Pick<CompareState, "scopes">, scope: string): ScopeState {
  return state.scopes[scope] ?? EMPTY_SCOPE;
}

/** Give each new run the lowest palette slot not used by the others in its scope. */
function assignColors(
  runColors: Record<string, number>,
  runs: CompareRunRef[],
): Record<string, number> {
  const next = { ...runColors };
  const used = new Set(runs.map((r) => next[r.runId]).filter((i): i is number => i !== undefined));
  for (const run of runs) {
    if (next[run.runId] !== undefined) continue;
    let slot = 0;
    while (used.has(slot) && slot < SERIES_PALETTE.length) slot += 1;
    if (slot >= SERIES_PALETTE.length) slot = Object.keys(next).length % SERIES_PALETTE.length;
    next[run.runId] = slot;
    used.add(slot);
  }
  return next;
}

/** Lowest free palette slots for names without one (a name keeps its slot). */
function assignNameSlots(slots: Record<string, number>, names: string[]): Record<string, number> {
  const next = { ...slots };
  const used = new Set(Object.values(next));
  for (const name of names) {
    if (next[name] !== undefined) continue;
    let slot = 0;
    while (used.has(slot) && slot < SERIES_PALETTE.length) slot += 1;
    if (slot >= SERIES_PALETTE.length) slot = Object.keys(next).length % SERIES_PALETTE.length;
    next[name] = slot;
    used.add(slot);
  }
  return next;
}

function dedupe(runs: CompareRunRef[]): CompareRunRef[] {
  const seen = new Set<string>();
  return runs.filter((r) => (seen.has(r.runId) ? false : (seen.add(r.runId), true)));
}

export const useCompareStore = create<CompareState>()(
  persist(
    (set, get) => {
      const updateScope = (scope: string, patch: (current: ScopeState) => Partial<ScopeState>) =>
        set((state) => {
          const current = getScope(state, scope);
          return { scopes: { ...state.scopes, [scope]: { ...current, ...patch(current) } } };
        });
      return {
        scopes: {},
        columns: DEFAULT_COLUMNS,
        period: "full",
        valueMode: "values",
        equityMode: "cumulative",
        periodFreq: "Y",
        runColors: {},
        rowMode: "runs",
        strategyColumns: DEFAULT_STRATEGY_COLUMNS,
        strategyEquityMode: "stacked",
        strategyColors: {},
        sidePanel: DEFAULT_SIDE_PANEL,
        pinnedMetric: null,
        setRuns: (scope, runs) =>
          set((state) => {
            const current = getScope(state, scope);
            const nextRuns = dedupe(runs).slice(0, MAX_COMPARE_RUNS);
            const ids = new Set(nextRuns.map((r) => r.runId));
            return {
              runColors: assignColors(state.runColors, nextRuns),
              scopes: {
                ...state.scopes,
                [scope]: {
                  ...current,
                  runs: nextRuns,
                  baselineRunId: current.baselineRunId && ids.has(current.baselineRunId) ? current.baselineRunId : null,
                  hidden: current.hidden.filter((id) => ids.has(id)),
                },
              },
            };
          }),
        toggleRun: (scope, run) => {
          const current = getScope(get(), scope);
          if (current.runs.some((r) => r.runId === run.runId)) {
            get().removeRun(scope, run.runId);
            return true;
          }
          if (current.runs.length >= MAX_COMPARE_RUNS) return false;
          get().setRuns(scope, [...current.runs, run]);
          return true;
        },
        landRun: (scope, recent) => {
          if (recent.length === 0) return;
          const current = getScope(get(), scope);
          const baselineRunId = current.baselineRunId ?? recent[1]?.runId ?? null;
          const baseline = current.runs.find((r) => r.runId === baselineRunId)
            ?? recent.find((r) => r.runId === baselineRunId);
          const runs = baseline && !recent.some((r) => r.runId === baseline.runId)
            ? [...recent, baseline]
            : recent;
          get().setRuns(scope, runs);
          updateScope(scope, () => ({ baselineRunId: baseline ? baseline.runId : null }));
        },
        applyComparison: (scope, state) => {
          get().setRuns(scope, state.runs ?? []);
          const ids = new Set(getScope(get(), scope).runs.map((r) => r.runId));
          updateScope(scope, () => ({
            baselineRunId: state.baselineRunId && ids.has(state.baselineRunId) ? state.baselineRunId : null,
            hidden: (state.hidden ?? []).filter((id) => ids.has(id)),
            splitDate: state.splitDate ?? null,
            customStart: state.customStart ?? null,
            customEnd: state.customEnd ?? null,
          }));
          if (state.pinnedMetric !== undefined) get().setPinnedMetric(state.pinnedMetric);
          set((prev) => ({
            columns: state.columns && state.columns.length > 0 ? state.columns : prev.columns,
            period: state.period ?? prev.period,
            valueMode: state.valueMode ?? prev.valueMode,
            rowMode: state.rowMode ?? prev.rowMode,
          }));
        },
        captureComparison: (scope) => {
          const state = get();
          const current = getScope(state, scope);
          return {
            runs: current.runs,
            baselineRunId: current.baselineRunId,
            hidden: current.hidden,
            splitDate: current.splitDate,
            customStart: current.customStart ?? null,
            customEnd: current.customEnd ?? null,
            pinnedMetric: state.pinnedMetric,
            columns: state.columns,
            period: state.period,
            valueMode: state.valueMode,
            rowMode: state.rowMode,
          };
        },
        removeRun: (scope, runId) =>
          updateScope(scope, (current) => ({
            runs: current.runs.filter((r) => r.runId !== runId),
            baselineRunId: current.baselineRunId === runId ? null : current.baselineRunId,
            hidden: current.hidden.filter((id) => id !== runId),
          })),
        setBaseline: (scope, runId) =>
          updateScope(scope, (current) => ({
            baselineRunId: runId && current.baselineRunId !== runId ? runId : null,
          })),
        toggleHidden: (scope, runId) =>
          updateScope(scope, (current) => ({
            hidden: current.hidden.includes(runId)
              ? current.hidden.filter((id) => id !== runId)
              : [...current.hidden, runId],
          })),
        setSplitDate: (scope, splitDate) => updateScope(scope, () => ({ splitDate })),
        setCustomRange: (scope, customStart, customEnd) => updateScope(scope, () => ({ customStart, customEnd })),
        setPinnedMetric: (key) =>
          set((state) => {
            if (!key) return { pinnedMetric: null };
            const panel = { ...DEFAULT_SIDE_PANEL, ...state.sidePanel };
            return {
              pinnedMetric: key,
              sidePanel: { ...panel, open: true, kind: panel.kind === "periods" ? "metric" : panel.kind, metric: key, y: key },
            };
          }),
        setColumns: (columns) => set({ columns: columns.length > 0 ? columns : DEFAULT_COLUMNS }),
        setPeriod: (period) => set({ period }),
        setValueMode: (valueMode) => set({ valueMode }),
        setEquityMode: (equityMode) => set({ equityMode }),
        setPeriodFreq: (periodFreq) => set({ periodFreq }),
        setRowMode: (rowMode) => set({ rowMode }),
        setStrategyColumns: (columns) =>
          set({ strategyColumns: columns.length > 0 ? columns : DEFAULT_STRATEGY_COLUMNS }),
        setStrategyEquityMode: (strategyEquityMode) => set({ strategyEquityMode }),
        assignStrategyColors: (names) => {
          const current = get().strategyColors;
          if (names.every((n) => current[n] !== undefined)) return;
          set({ strategyColors: assignNameSlots(current, names) });
        },
        setSidePanel: (patch) =>
          set((state) => {
            // Choosing another bar metric or scatter Y in the panel releases the pin.
            const moved = (patch.metric !== undefined && patch.metric !== state.pinnedMetric)
              || (patch.y !== undefined && patch.y !== state.pinnedMetric);
            return {
              sidePanel: { ...DEFAULT_SIDE_PANEL, ...state.sidePanel, ...patch },
              ...(moved && state.pinnedMetric ? { pinnedMetric: null } : {}),
            };
          }),
      };
    },
    { name: "photondesk-compare-workbench", version: 1 },
  ),
);

/** The fixed colour of a strategy, by name. */
export function strategyColor(
  strategyColors: Record<string, number>,
  name: string,
  palette: readonly string[],
): string {
  const slot = strategyColors[name] ?? 0;
  return palette[slot % palette.length];
}

/** The fixed colour of a run (falls back to the first slot before assignment). */
export function runColor(
  runColors: Record<string, number>,
  runId: string,
  palette: readonly string[],
): string {
  const slot = runColors[runId] ?? 0;
  return palette[slot % palette.length];
}

/** Below this CIEDE2000 distance two chart lines read as one colour (amber vs brown is 25.7). */
export const NEAR_COLOR_DELTA = 26;

/**
 * Colours for the runs shown together in one view, all distinct and none near
 * another. Each run keeps its own slot when that colour is free and not near a
 * colour an earlier run in the view took (slots are assigned per run over time,
 * so three runs can hold, say, amber, orange and brown). Otherwise it takes the
 * free slot farthest from the colours already taken. With more runs than
 * colours the palette wraps. `reserved` colours (e.g. the portfolio line's) are
 * kept apart from too. Strategies shown together use it with their name slots.
 */
export function distinctRunColors(
  runColors: Record<string, number>,
  runIds: string[],
  palette: readonly string[],
  reserved: readonly string[] = [],
): Map<string, string> {
  const out = new Map<string, string>();
  const used = new Set<number>();
  const taken: string[] = [...reserved];
  const nearTaken = (color: string) => taken.some((c) => deltaE(c, color) < NEAR_COLOR_DELTA);
  const take = (runId: string, slot: number) => {
    used.add(slot);
    taken.push(palette[slot]);
    out.set(runId, palette[slot]);
  };
  const pending: string[] = [];
  for (const runId of runIds) {
    if (out.has(runId) || pending.includes(runId)) continue;
    const slot = (runColors[runId] ?? 0) % palette.length;
    if (used.has(slot) || nearTaken(palette[slot])) pending.push(runId);
    else take(runId, slot);
  }
  for (const runId of pending) {
    let best = -1;
    let bestDistance = -1;
    for (let slot = 0; slot < palette.length; slot += 1) {
      if (used.has(slot)) continue;
      const distance = taken.length === 0 ? Infinity : Math.min(...taken.map((c) => deltaE(c, palette[slot])));
      if (distance > bestDistance) {
        best = slot;
        bestDistance = distance;
      }
    }
    if (best === -1) {
      const slot = out.size % palette.length;
      out.set(runId, palette[slot]);
    } else {
      take(runId, best);
    }
  }
  return out;
}

/** Metric columns with the pinned metric first (added when it is not chosen). */
export function withPinnedFirst(columns: string[], pinned: string | null): string[] {
  if (!pinned) return columns;
  return [pinned, ...columns.filter((key) => key !== pinned)];
}
