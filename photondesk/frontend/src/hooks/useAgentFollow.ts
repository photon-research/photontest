// Agents steer this window (plan 5.2, G6). Events arrive on /ws/events:
// - agent_open: show a script line, a run, or a run's results tab. With
//   "Follow the agent" on it opens at once; off, it waits as a prompt.
// - agent_snapshot_request: draw the run's charts off screen and upload a PNG
//   (view_run), whatever the switch says: it changes nothing on screen. With
//   several Desk windows open only one draws: the one last focused.
// - agent runs (run_created / run_finished): with Follow on, open the portfolio,
//   then the finished run.
// A portfolio in another workspace switches to it first, as a link does.

import { useCallback, useEffect, useRef } from "react";
import { getSession } from "@/api/sessions";
import { uploadSnapshot } from "@/api/agentGui";
import { requestScriptLine } from "@/codemirror/guiCursor";
import { getRunCached } from "@/stores/runCache";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import { useSessionStore } from "@/stores/sessionStore";
import { useThemeStore } from "@/stores/themeStore";
import {
  DESK_EVENT,
  RESULTS_VIEW_EVENT,
  SHOW_SESSION_EVENT,
  useAgentFollowStore,
  type AgentOpenRequest,
} from "@/stores/agentFollowStore";
import { renderRunSnapshot } from "@/utils/runSnapshot";
import { UNTITLED_SCRIPT } from "@/constants/words";

interface Options {
  /** Layout, workspaces and the active workspace's portfolios are loaded. */
  ready: boolean;
  activeWorkspace: number;
  switchWorkspace: (index: number) => void;
}

/** Open what the request names in this window (its workspace is the active one). */
export async function openAgentRequest(r: AgentOpenRequest): Promise<void> {
  // A portfolio the agent just made is not in the list yet; tabs only open listed ones.
  const sessions = useSessionStore.getState();
  if (!sessions.sessions.some((s) => s.id === r.session_id)) {
    await sessions.fetchSessions({ workspace_id: r.workspace_id });
  }
  if (r.run_id) {
    useResultsViewStore.setState({ pending: { sessionId: r.session_id, runId: r.run_id, tab: r.tab, period: null } });
  }
  window.dispatchEvent(new CustomEvent("photondesk:open-session", {
    detail: { sessionId: r.session_id, name: r.name ?? UNTITLED_SCRIPT, runId: r.run_id ?? undefined, line: r.line ?? undefined },
  }));
  // A run already on screen takes the tab now; another run takes it when it shows.
  if (r.run_id) window.dispatchEvent(new CustomEvent(RESULTS_VIEW_EVENT));
  if (r.line) requestScriptLine(r.session_id, r.line, r.col);
}

// Which open window draws view_run pictures: the one the owner focused last,
// kept in localStorage (shared by every Desk window of this browser). A window
// that closes gives the role up; with no owner, any visible window draws.
export const SNAPSHOT_WINDOW_KEY = "photondesk.snapshotWindow";
const WINDOW_ID = Math.random().toString(36).slice(2) + Date.now().toString(36);

export function claimSnapshotWindow(): void {
  try {
    window.localStorage.setItem(SNAPSHOT_WINDOW_KEY, WINDOW_ID);
  } catch { /* storage blocked: every window draws, as before */ }
}

function releaseSnapshotWindow(): void {
  try {
    if (window.localStorage.getItem(SNAPSHOT_WINDOW_KEY) === WINDOW_ID) window.localStorage.removeItem(SNAPSHOT_WINDOW_KEY);
  } catch { /* nothing to give up */ }
}

/** True when this window should answer a snapshot request. */
export function drawsSnapshots(): boolean {
  let owner: string | null = null;
  try {
    owner = window.localStorage.getItem(SNAPSHOT_WINDOW_KEY);
  } catch {
    return true;
  }
  return owner ? owner === WINDOW_ID : document.visibilityState !== "hidden";
}

export async function answerSnapshot(event: { request_id: string; run_id: string; session_id: string }): Promise<void> {
  const run = await getRunCached(event.session_id, event.run_id);
  let name: string | null = null;
  try {
    name = (await getSession(event.session_id)).name ?? null;
  } catch { /* the title just names the run */ }
  const title = `${name ?? "Portfolio"} · run #${run.run_number} · ${run.created_at.slice(0, 16).replace("T", " ")}`;
  const png = await renderRunSnapshot(run, useThemeStore.getState().theme, title);
  await uploadSnapshot(event.request_id, png);
}

export function useAgentFollow({ ready, activeWorkspace, switchWorkspace }: Options): void {
  const waiting = useRef<AgentOpenRequest | null>(null);
  const where = useRef({ activeWorkspace, switchWorkspace });
  where.current = { activeWorkspace, switchWorkspace };

  const show = useCallback((r: AgentOpenRequest) => {
    if (r.workspace_id !== where.current.activeWorkspace) {
      waiting.current = r;
      where.current.switchWorkspace(r.workspace_id);
      return;
    }
    void openAgentRequest(r);
  }, []);

  useEffect(() => {
    const r = waiting.current;
    if (!r || !ready || r.workspace_id !== activeWorkspace) return;
    waiting.current = null;
    // After the workspace's layout has mounted, as a link does.
    window.requestAnimationFrame(() => void openAgentRequest(r));
  }, [ready, activeWorkspace]);

  // The window's own requests (Library open of a script kept in another
  // workspace) use the same open path, whatever the Follow switch says.
  useEffect(() => {
    const handler = (e: Event) => {
      const request = (e as CustomEvent<AgentOpenRequest>).detail;
      if (request?.session_id) show(request);
    };
    window.addEventListener(SHOW_SESSION_EVENT, handler);
    return () => window.removeEventListener(SHOW_SESSION_EVENT, handler);
  }, [show]);

  useEffect(() => {
    if (document.hasFocus()) claimSnapshotWindow();
    window.addEventListener("focus", claimSnapshotWindow);
    window.addEventListener("pagehide", releaseSnapshotWindow);
    return () => {
      window.removeEventListener("focus", claimSnapshotWindow);
      window.removeEventListener("pagehide", releaseSnapshotWindow);
      releaseSnapshotWindow();
    };
  }, []);

  useEffect(() => {
    const followRun = async (sessionId: string, runId: string | null) => {
      const session = await getSession(sessionId);
      show({
        session_id: session.id, name: session.name ?? null, workspace_id: session.workspace_id,
        run_id: runId, line: null, col: null, tab: null,
      });
    };
    const handler = (e: Event) => {
      const data = (e as CustomEvent<Record<string, unknown>>).detail ?? {};
      const follow = useAgentFollowStore.getState().follow;
      if (data.type === "agent_open") {
        const request = data as unknown as AgentOpenRequest;
        if (follow) show(request);
        else useAgentFollowStore.getState().setPrompt(request);
      } else if (data.type === "agent_snapshot_request") {
        if (!drawsSnapshots()) return;
        void answerSnapshot(data as never).catch(() => { /* the agent hears the timeout */ });
      } else if (follow && data.source_kind === "agent" && typeof data.session_id === "string") {
        if (data.type === "run_created") void followRun(data.session_id, null).catch(() => {});
        if (data.type === "run_finished" && data.status === "completed") {
          void followRun(data.session_id, String(data.run_id)).catch(() => {});
        }
      }
    };
    window.addEventListener(DESK_EVENT, handler);
    return () => window.removeEventListener(DESK_EVENT, handler);
  }, [show]);
}
