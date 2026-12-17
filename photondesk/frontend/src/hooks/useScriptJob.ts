import { useEffect } from "react";
import { openProgressSocket } from "@/api/ws";
import { TERMINAL, useScriptJobStore } from "@/stores/scriptJobStore";
import type { SweepProgressEvent } from "@/types/sweep";

/**
 * Loads a script job's detail and, while it runs, follows /ws/sweeps for its
 * progress; when it ends the detail (with its analysis) is read again. Every
 * (re)connect re-reads the detail so an end missed while offline still lands.
 */
export function useScriptJob(sessionId: string, sweepId: string | null) {
  const detail = useScriptJobStore((s) => (sweepId ? s.details[sweepId] ?? null : null));
  const progress = useScriptJobStore((s) => (sweepId ? s.progress[sweepId] ?? null : null));
  const status = detail?.sweep.status;
  const running = !!detail && !TERMINAL.has(detail.sweep.status);

  useEffect(() => {
    if (!sweepId) return;
    const cached = useScriptJobStore.getState().details[sweepId];
    if (!cached || !TERMINAL.has(cached.sweep.status)) void useScriptJobStore.getState().loadDetail(sessionId, sweepId).catch(() => {});
  }, [sessionId, sweepId]);

  useEffect(() => {
    if (!sweepId || !running) return;
    const { applyEvent, loadDetail } = useScriptJobStore.getState();
    return openProgressSocket(
      `/ws/sweeps/${sweepId}`,
      (data) => {
        const event = data as unknown as SweepProgressEvent;
        if (event.sweep_id !== sweepId) return false;
        applyEvent(event);
        const done = event.type === "sweep_completed" || event.type === "sweep_cancelled";
        if (done) void loadDetail(sessionId, sweepId).catch(() => {});
        return done;
      },
      () => { void loadDetail(sessionId, sweepId).catch(() => {}); },
    );
  }, [sessionId, sweepId, running]);

  return { detail, progress, running, status };
}
