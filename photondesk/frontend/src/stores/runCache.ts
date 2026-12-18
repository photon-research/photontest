/**
 * runId-keyed in-memory cache for full RunOut results.
 *
 * Every results tab switch / run re-selection previously called the network
 * `getRun` again, refetching the entire RunOut (metrics + equity_series + trades
 * + logs) each time. A completed run is immutable, so re-opening it should be
 * served from memory. `getRunCached` wraps `getRun`: the first fetch for a runId
 * hits the network; subsequent reads of the same runId are served from cache
 * (fetch called once).
 *
 * Only terminal results (completed / failed / cancelled / orphaned) are cached — an
 * in-flight run (pending / queued / running) is never cached, so a later poll
 * always re-fetches and captures the final result. The cache is invalidated
 * per-session when a new run completes (`invalidateSessionRunCache`) to bound
 * memory and stay correct if a run is re-executed or deleted.
 */
import { patchRunLabel } from "@/api/compare";
import { getRun } from "@/api/runs";
import { TERMINAL_RUN_STATUSES, type RunResult } from "@/types/run";

// runId -> resolved RunResult (only terminal results are stored).
const _cache = new Map<string, RunResult>();
// sessionId -> set of runIds cached for that session (for scoped invalidation).
const _bySession = new Map<string, Set<string>>();
// runId -> in-flight promise, so concurrent reads of the same runId share one fetch.
const _inflight = new Map<string, Promise<RunResult>>();
// A request may finish after invalidation; its captured generation must still match.
const _generation = new Map<string, number>();

function _trackSessionRun(sessionId: string, runId: string): void {
  let set = _bySession.get(sessionId);
  if (!set) {
    set = new Set();
    _bySession.set(sessionId, set);
  }
  set.add(runId);
}

function _remember(sessionId: string, result: RunResult): void {
  if (!TERMINAL_RUN_STATUSES.has(result.status)) return;
  _cache.set(result.id, result);
  _trackSessionRun(sessionId, result.id);
}

/**
 * Fetch a run, serving terminal results from the runId-keyed cache.
 * The first call for a runId hits the network; repeat calls return the memoized
 * result without a second `getRun`.
 */
export async function getRunCached(
  sessionId: string,
  runId: string,
): Promise<RunResult> {
  const cached = _cache.get(runId);
  if (cached) return cached;

  const existing = _inflight.get(runId);
  if (existing) return existing;

  _trackSessionRun(sessionId, runId);
  const generation = _generation.get(runId) ?? 0;
  const p = getRun(sessionId, runId)
    .then((result) => {
      if ((_generation.get(runId) ?? 0) === generation) {
        _remember(sessionId, result);
      }
      return result;
    })
    .finally(() => {
      if (_inflight.get(runId) === p) _inflight.delete(runId);
    });
  _inflight.set(runId, p);
  return p;
}

/** What `saveRunNotes` announces, for views that hold their own copy of the run. */
export interface RunNotesSaved {
  runId: string;
  notes: string;
}

/**
 * Save a run's note. Only the note is sent, so the run's label stays. The cached
 * run is changed in place (other views share the object) and the
 * `photondesk:run-notes` event tells the open portfolio.
 */
export async function saveRunNotes(runId: string, text: string): Promise<void> {
  const { notes } = await patchRunLabel(runId, { notes: text });
  const cached = _cache.get(runId);
  if (cached) cached.notes = notes;
  window.dispatchEvent(new CustomEvent<RunNotesSaved>("photondesk:run-notes", { detail: { runId, notes } }));
}

/** Drop a single run from the cache (e.g. when it is deleted). */
export function invalidateRun(runId: string): void {
  _generation.set(runId, (_generation.get(runId) ?? 0) + 1);
  _cache.delete(runId);
  _inflight.delete(runId);
  for (const set of _bySession.values()) set.delete(runId);
}

/**
 * Invalidate all cached runs for a session. Called when a new run completes for
 * the session so stale aggregates never linger; immutable completed runs are
 * simply re-fetched once more on next access.
 */
export function invalidateSessionRunCache(sessionId: string): void {
  const set = _bySession.get(sessionId);
  if (!set) return;
  for (const runId of set) {
    _generation.set(runId, (_generation.get(runId) ?? 0) + 1);
    _cache.delete(runId);
    _inflight.delete(runId);
  }
  _bySession.delete(sessionId);
}

/** Test/diagnostic helper: clear the entire cache. */
export function _clearRunCache(): void {
  _cache.clear();
  _bySession.clear();
  _inflight.clear();
  _generation.clear();
}
