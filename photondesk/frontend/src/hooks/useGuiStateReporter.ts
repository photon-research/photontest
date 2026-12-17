// gui_state (plan 5.2): every 500 ms this window compares what it shows (the
// active script, its cursor and selection, the run, results tab and period from
// the address bar) with what it last sent, and posts the change. Only a visible
// window reports; focusing a window reports it again, so the agent sees the
// window the owner is using. The selection is the only script text sent (≤ 2 KB).

import { useEffect } from "react";
import { postGuiState, type GuiState } from "@/api/agentGui";
import { getSession } from "@/api/sessions";
import { getScriptCursor } from "@/codemirror/guiCursor";
import { useSessionStore } from "@/stores/sessionStore";
import { readUrlView } from "@/utils/urlView";

export const GUI_STATE_INTERVAL_MS = 500;

// The script file of each portfolio (the session list carries no path).
const paths = new Map<string, string | null>();
const asked = new Set<string>();

function scriptPath(sessionId: string | null): string | null {
  if (!sessionId) return null;
  if (!paths.has(sessionId) && !asked.has(sessionId)) {
    asked.add(sessionId);
    getSession(sessionId)
      .then((session) => paths.set(sessionId, session.origin_path ?? null))
      .catch(() => asked.delete(sessionId));
  }
  return paths.get(sessionId) ?? null;
}

export function currentGuiState(): GuiState {
  const { activeSessionId } = useSessionStore.getState();
  const cursor = getScriptCursor(activeSessionId);
  const view = readUrlView();
  return {
    session_id: activeSessionId ?? null,
    path: scriptPath(activeSessionId ?? null),
    line: cursor?.line ?? null,
    col: cursor?.col ?? null,
    selection: cursor?.selection ?? null,
    run_id: view.run,
    tab: view.tab,
    period: view.period ?? null,
  };
}

export function useGuiStateReporter(): void {
  useEffect(() => {
    let last = "";
    let sending = false;
    const tick = () => {
      if (document.visibilityState === "hidden" || sending) return;
      const state = currentGuiState();
      const key = JSON.stringify(state);
      if (key === last) return;
      sending = true;
      last = key; // a failed post is not repeated every tick; the next change or focus sends again
      postGuiState(state)
        .catch(() => { /* Desk restarting or older: nothing to show the owner */ })
        .finally(() => { sending = false; });
    };
    const refocus = () => { last = ""; };
    const timer = window.setInterval(tick, GUI_STATE_INTERVAL_MS);
    window.addEventListener("focus", refocus);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refocus);
    };
  }, []);
}
