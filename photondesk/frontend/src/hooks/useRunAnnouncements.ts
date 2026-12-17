// Runs created or finished outside this window (an agent's POST /api/rts/run)
// show up without a reload. One socket per window on /ws/events: a new agent
// run refreshes the portfolio list when its portfolio is new; a finished agent
// run goes out as the existing `photondesk:run-completed` event, which the
// portfolio's tab (run strip, results) and the Compare browser already handle.
// Runs this window starts report through their own progress socket instead.

import { useEffect } from "react";
import { openProgressSocket } from "@/api/ws";
import { useSessionStore } from "@/stores/sessionStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { DESK_EVENT } from "@/stores/agentFollowStore";

export interface RunAnnouncement {
  type: "run_created" | "run_finished";
  run_id: string;
  session_id: string;
  status: string;
  source_kind: string | null;
}

export function handleRunAnnouncement(event: RunAnnouncement): void {
  if (event.source_kind !== "agent") return;
  if (event.type === "run_created") {
    const known = useSessionStore.getState().sessions.some((s) => s.id === event.session_id);
    if (!known) {
      void useSessionStore.getState().fetchSessions({ workspace_id: useWorkspaceStore.getState().activeIndex });
    }
    return;
  }
  window.dispatchEvent(
    new CustomEvent("photondesk:run-completed", {
      detail: { sessionId: event.session_id, runId: event.run_id },
    }),
  );
}

export function useRunAnnouncements(): void {
  useEffect(
    () =>
      openProgressSocket("/ws/events", (data) => {
        window.dispatchEvent(new CustomEvent(DESK_EVENT, { detail: data })); // agent requests (useAgentFollow)
        if (data.type === "run_created" || data.type === "run_finished") {
          handleRunAnnouncement(data as unknown as RunAnnouncement);
        }
        return false; // never terminal: listen for the life of the window
      }),
    [],
  );
}
