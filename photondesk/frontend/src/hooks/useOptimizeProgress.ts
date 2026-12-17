import { useEffect, useRef, useState } from "react";
import { openProgressSocket } from "@/api/ws";
import type { OptimizeProgressEvent } from "@/types/optimize";

const TERMINAL = new Set(["optimization_completed", "optimization_failed", "optimization_cancelled"]);

/**
 * Latest progress event of one optimization. The socket reconnects after a
 * drop; `onReconnect` runs on every reconnect so the caller can re-read state
 * that changed while the socket was down.
 */
export function useOptimizeProgress(
  optimizationId: string | null,
  onReconnect?: () => void,
): OptimizeProgressEvent | null {
  const [lastEvent, setLastEvent] = useState<OptimizeProgressEvent | null>(null);
  const onReconnectRef = useRef(onReconnect);
  onReconnectRef.current = onReconnect;

  useEffect(() => {
    if (!optimizationId) return;
    let opened = false;
    return openProgressSocket(
      `/ws/optimize/${optimizationId}`,
      (data) => {
        const event = data as unknown as OptimizeProgressEvent;
        setLastEvent(event);
        return TERMINAL.has(event.type);
      },
      () => {
        if (opened) onReconnectRef.current?.();
        opened = true;
      },
    );
  }, [optimizationId]);

  return lastEvent?.optimization_id === optimizationId ? lastEvent : null;
}
