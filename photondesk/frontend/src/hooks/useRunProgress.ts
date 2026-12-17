import { useState, useEffect, useRef, useCallback } from "react";
import { createWs } from "@/api/ws";
import { getRun } from "@/api/runs";
import { TERMINAL_RUN_STATUSES, type RunLogEntry } from "@/types/run";

export interface RunProgress {
  phase: string | null;
  percent: number;
  message: string | null;
  done: boolean;
  error: string | null;
  cancelled: boolean;
  startedAt: number | null;
  logs: RunLogEntry[];
  /**
   * L10: true once the live log buffer hit `MAX_LOGS` and at least one further
   * log/progress message was dropped. The backend also caps its persisted log
   * at 500 (`run_manager._run_core`), so this mirrors that bound — the UI shows
   * a "first 500 lines" indicator instead of silently swallowing the overflow.
   */
  logsTruncated: boolean;
}

const INITIAL: RunProgress = {
  phase: null,
  percent: 0,
  message: null,
  done: false,
  error: null,
  cancelled: false,
  startedAt: null,
  logs: [],
  logsTruncated: false,
};

const MAX_LOGS = 500;

// WS reconnect/backoff (L5). A run WS that drops before a terminal event is
// retried with exponential backoff (capped). The backend per-run replay buffer
// re-delivers any events missed during the gap, so a reconnect catches up. We
// cap attempts so a permanently-down backend doesn't spin a reconnect storm;
// after the cap the hook polls the run until it reaches a terminal status, so
// the session never stays "running" after a backend restart.
const RECONNECT_BASE_MS = 500;
const RECONNECT_MAX_MS = 10_000;
const MAX_RECONNECT_ATTEMPTS = 6;
const POLL_MS = 5_000;

export function useRunProgress(runId: string | null, sessionId: string): RunProgress {
  const [progress, setProgress] = useState<RunProgress>(INITIAL);
  const logsRef = useRef<RunLogEntry[]>([]);
  const truncatedRef = useRef(false);
  const rafRef = useRef<number | null>(null);

  const flushLogs = useCallback(() => {
    rafRef.current = null;
    setProgress((prev) => ({ ...prev, logs: [...logsRef.current] }));
  }, []);

  const scheduleFlush = useCallback(() => {
    if (rafRef.current === null) {
      rafRef.current = requestAnimationFrame(flushLogs);
    }
  }, [flushLogs]);

  useEffect(() => {
    if (!runId) {
      logsRef.current = [];
      truncatedRef.current = false;
      setProgress(INITIAL);
      return;
    }

    logsRef.current = [];
    truncatedRef.current = false;
    setProgress(INITIAL);

    let ws: WebSocket | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let pollTimer: ReturnType<typeof setTimeout> | null = null;
    let attempts = 0;
    let done = false; // a terminal event was received — stop reconnecting
    let disposed = false; // effect cleanup ran — stop reconnecting

    const markDone = () => {
      done = true;
    };

    // L10: once the buffer is full, further messages are dropped — surface that
    // (idempotently) so the UI can show a truncation indicator.
    const noteTruncated = () => {
      if (truncatedRef.current) return;
      truncatedRef.current = true;
      setProgress((prev) => ({ ...prev, logsTruncated: true }));
    };

    const handleMessage = (e: { data: string }) => {
      try {
        const data = JSON.parse(e.data);

        // A delivered message proves the connection is healthy, so reset the
        // backoff budget. Resetting on bare `onopen` would be too eager — a
        // socket that opens then immediately drops without delivering anything
        // is still effectively failing and must count toward the give-up cap.
        attempts = 0;

        if (data.type === "started") {
          setProgress((prev) => ({
            ...prev,
            phase: data.phase ?? "init",
            percent: prev.percent || 0,
            startedAt: prev.startedAt ?? Date.now(),
          }));
        } else if (data.type === "progress") {
          if (data.message) {
            if (logsRef.current.length < MAX_LOGS) {
              logsRef.current.push({
                ts: Date.now(),
                type: "progress",
                level: "info",
                message: data.message,
              });
              scheduleFlush();
            } else {
              noteTruncated();
            }
          }
          setProgress((prev) => ({
            ...prev,
            phase: data.phase ?? prev.phase,
            percent: data.percent ?? prev.percent,
            message: data.message ?? prev.message,
            startedAt: prev.startedAt ?? Date.now(),
          }));
        } else if (data.type === "log" || data.type === "error") {
          if (logsRef.current.length < MAX_LOGS) {
            logsRef.current.push({
              ts: Date.now(),
              type: data.type,
              level: data.level ?? "info",
              message: data.message ?? "",
            });
            scheduleFlush();
          } else {
            noteTruncated();
          }
        } else if (TERMINAL_RUN_STATUSES.has(data.type)) {
          applyTerminal(data.type, data.error);
        }
      } catch {
        // ignore malformed messages
      }
    };

    function applyTerminal(type: string, error: string | null | undefined) {
      markDone();
      if (type === "completed") {
        setProgress((prev) => ({
          ...prev,
          phase: "done",
          percent: 100,
          done: true,
          logs: [...logsRef.current],
        }));
      } else if (type === "failed") {
        setProgress((prev) => ({
          ...prev,
          phase: "failed",
          done: true,
          error: error ?? "Run failed",
          logs: [...logsRef.current],
        }));
      } else if (type === "cancelled") {
        setProgress((prev) => ({
          ...prev,
          phase: "cancelled",
          done: true,
          cancelled: true,
          logs: [...logsRef.current],
        }));
      } else {
        setProgress((prev) => ({
          ...prev,
          phase: "orphaned",
          done: true,
          error: error ?? "Interrupted by application restart",
          logs: [...logsRef.current],
        }));
      }
    }

    const poll = async () => {
      if (done || disposed) return;
      try {
        const run = await getRun(sessionId, runId);
        if (done || disposed) return;
        if (TERMINAL_RUN_STATUSES.has(run.status)) {
          applyTerminal(run.status, run.error_message);
          return;
        }
      } catch {
        // backend still down: keep polling
      }
      pollTimer = setTimeout(poll, POLL_MS);
    };

    const scheduleReconnect = () => {
      if (done || disposed) return;
      if (attempts >= MAX_RECONNECT_ATTEMPTS) {
        pollTimer = setTimeout(poll, POLL_MS);
        return;
      }
      const delay = Math.min(
        RECONNECT_BASE_MS * 2 ** attempts,
        RECONNECT_MAX_MS,
      );
      attempts += 1;
      reconnectTimer = setTimeout(connect, delay);
    };

    function connect() {
      if (done || disposed) return;
      ws = createWs(`/ws/runs/${runId}`);

      ws.onmessage = handleMessage;
      // A drop before a terminal event triggers a backed-off reconnect; the
      // backend replay buffer fills the gap on the new connection.
      ws.onclose = () => {
        if (!done && !disposed) scheduleReconnect();
      };
      ws.onerror = () => {
        // onclose typically follows onerror; let onclose drive the reconnect.
      };
    }

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      if (pollTimer !== null) clearTimeout(pollTimer);
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (
        ws &&
        (ws.readyState === WebSocket.OPEN ||
          ws.readyState === WebSocket.CONNECTING)
      ) {
        ws.close();
      }
    };
  }, [runId, sessionId, scheduleFlush]);

  return progress;
}
