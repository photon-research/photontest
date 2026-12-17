// Baseline and link state of the results view (G2, G5).
//
// The baseline is one pinned run per portfolio, kept as the run tag "baseline"
// (existing run metadata, no new table; tagged runs are never reclaimed). Pins
// made in this page are remembered here until the run list reloads with them.
// A link may name a baseline and a run/tab to open; both are read once from the
// address bar when the app starts, so a tab that mounts later still finds them.

import { create } from "zustand";
import { listRuns, promoteRun } from "@/api/runs";
import { getScope, sessionScope, useCompareStore } from "@/stores/compareStore";
import { readUrlView } from "@/utils/urlView";

export const BASELINE_TAG = "baseline";

/** The portfolio of a workbench scope ("session:<id>"), or null for the global scope. */
export function scopeSessionId(scope: string): string | null {
  return scope.startsWith("session:") ? scope.slice("session:".length) : null;
}

export interface TaggedRun {
  id: string;
  status?: string;
  tags?: string[];
}

interface PendingView {
  sessionId: string;
  runId: string;
  tab: string | null;
  /** The results period a link named (G3), as written in the link. */
  period?: string | null;
  /** The breakdown view a link named (G4). */
  view?: string | null;
}

interface ResultsViewState {
  /** Pins and unpins made in this page, per portfolio (null = no baseline). */
  pinned: Record<string, string | null>;
  /** The baseline a link named, per portfolio: shown, never saved. */
  linked: Record<string, string>;
  /** The run and tab a link asked for, until the portfolio's tab takes them. */
  pending: PendingView | null;
  /**
   * THE baseline action (pin with a run id, unpin with null): the run tag, the
   * results view and the portfolio's Runs workbench change together. Pin buttons,
   * the workbench B key and restoring a saved comparison all go through it.
   */
  setBaseline: (sessionId: string, runId: string | null) => Promise<void>;
  /** The linked run id for this portfolio, once (the tab then shows it). */
  takePendingRun: (sessionId: string) => string | null;
  /** The linked tab and period when `runId` is the linked run, once. */
  takePendingView: (runId: string) => { tab: string | null; period: string | null; view: string | null } | null;
}

function initialLinkState(): Pick<ResultsViewState, "linked" | "pending"> {
  if (typeof window === "undefined") return { linked: {}, pending: null };
  const view = readUrlView();
  if (!view.session) return { linked: {}, pending: null };
  return {
    linked: view.baseline ? { [view.session]: view.baseline } : {},
    pending: view.run ? { sessionId: view.session, runId: view.run, tab: view.tab, period: view.period ?? null, view: view.view ?? null } : null,
  };
}

const withTag = (tags: string[] | undefined, on: boolean) => {
  const rest = (tags ?? []).filter((t) => t !== BASELINE_TAG);
  return on ? [...rest, BASELINE_TAG] : rest;
};

/** Tag `keep` and untag every other run of the portfolio (null: untag all), from its current tags. */
async function retag(sessionId: string, keep: string | null): Promise<void> {
  const runs = await listRuns(sessionId);
  const updates = runs
    .filter((r) => (r.id === keep) !== !!r.tags?.includes(BASELINE_TAG))
    .map((r) => promoteRun(sessionId, r.id, { tags: withTag(r.tags, r.id === keep) }));
  await Promise.all(updates);
}

/** Set the session-scope workbench baseline to exactly `runId` (compareStore's setter toggles). */
function syncWorkbench(sessionId: string, runId: string | null): void {
  const scope = sessionScope(sessionId);
  const current = getScope(useCompareStore.getState(), scope).baselineRunId;
  if (current !== runId) useCompareStore.getState().setBaseline(scope, runId ?? current);
}

export const useResultsViewStore = create<ResultsViewState>()((set, get) => ({
  pinned: {},
  ...initialLinkState(),

  setBaseline: async (sessionId, runId) => {
    const before = get().pinned;
    const beforeWorkbench = getScope(useCompareStore.getState(), sessionScope(sessionId)).baselineRunId;
    set((s) => ({ pinned: { ...s.pinned, [sessionId]: runId }, linked: without(s.linked, sessionId) }));
    syncWorkbench(sessionId, runId);
    try {
      await retag(sessionId, runId);
    } catch (error) {
      set({ pinned: before });
      syncWorkbench(sessionId, beforeWorkbench);
      throw error;
    }
  },

  takePendingRun: (sessionId) => {
    const pending = get().pending;
    return pending && pending.sessionId === sessionId ? pending.runId : null;
  },

  takePendingView: (runId) => {
    const pending = get().pending;
    if (!pending || pending.runId !== runId) return null;
    set({ pending: null });
    return { tab: pending.tab, period: pending.period ?? null, view: pending.view ?? null };
  },
}));

function without(map: Record<string, string>, key: string): Record<string, string> {
  if (!(key in map)) return map;
  const next = { ...map };
  delete next[key];
  return next;
}

/**
 * The portfolio's baseline run: a linked one, else a pin made in this page, else
 * the run tagged "baseline". Only a completed run of `runs` counts.
 */
export function baselineRunId(
  state: Pick<ResultsViewState, "pinned" | "linked">,
  sessionId: string | undefined,
  runs: TaggedRun[] | undefined,
): string | null {
  if (!sessionId || !runs) return null;
  const candidate = sessionId in state.linked
    ? state.linked[sessionId]
    : sessionId in state.pinned
      ? state.pinned[sessionId]
      : runs.find((r) => r.tags?.includes(BASELINE_TAG))?.id ?? null;
  return candidate && runs.some((r) => r.id === candidate && (r.status ?? "completed") === "completed")
    ? candidate
    : null;
}

/** Whether a run is its portfolio's baseline, by the same rule as `baselineRunId`. */
export function isBaselineRun(
  state: Pick<ResultsViewState, "pinned" | "linked">,
  sessionId: string,
  runId: string,
  tags: string[] | undefined,
): boolean {
  if (sessionId in state.linked) return state.linked[sessionId] === runId;
  if (sessionId in state.pinned) return state.pinned[sessionId] === runId;
  return !!tags?.includes(BASELINE_TAG);
}
