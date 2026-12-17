import { useEffect, useState } from "react";
import { openProgressSocket } from "@/api/ws";
import { useSweepStore } from "@/stores/sweepStore";
import type { SweepProgressEvent } from "@/types/sweep";

/**
 * Streams a sweep's progress into the sweep store (counts and terminal status)
 * and returns the latest event of THIS sweep. The socket reconnects after a
 * drop, and every (re)connect re-reads the sweep so a finish missed while the
 * socket was down still ends the progress view.
 */
export function useSweepProgress(sessionId: string, sweepId: string | null): SweepProgressEvent | null {
  const [lastEvent, setLastEvent] = useState<SweepProgressEvent | null>(null);

  useEffect(() => {
    setLastEvent(null);
    if (!sweepId) return;
    const { applySweepEvent, refreshSweep } = useSweepStore.getState();
    return openProgressSocket(
      `/ws/sweeps/${sweepId}`,
      (data) => {
        const event = data as unknown as SweepProgressEvent;
        if (event.sweep_id !== sweepId) return false;
        applySweepEvent(sessionId, event);
        setLastEvent(event);
        return event.type === "sweep_completed" || event.type === "sweep_cancelled";
      },
      () => {
        refreshSweep(sessionId, sweepId).catch(() => {});
      },
    );
  }, [sessionId, sweepId]);

  return lastEvent?.sweep_id === sweepId ? lastEvent : null;
}
