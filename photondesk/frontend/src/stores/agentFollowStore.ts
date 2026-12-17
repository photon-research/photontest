// "Follow the agent" (G6): when on, what an agent opens or runs takes focus in
// this window; when off, an agent's open request waits as a prompt. The switch
// is remembered per browser (localStorage), like other view preferences.

import { create } from "zustand";

export const FOLLOW_KEY = "photondesk.followAgent";
/** Every /ws/events message, re-sent in this window by useRunAnnouncements. */
export const DESK_EVENT = "photondesk:desk-event";
/** Show a portfolio in this window, switching to its workspace first (detail: AgentOpenRequest). */
export const SHOW_SESSION_EVENT = "photondesk:show-session";
/** Results panels re-read a pending run view (tab) an agent asked for. */
export const RESULTS_VIEW_EVENT = "photondesk:results-view";

/** An agent's request to show something (the agent_open event on /ws/events). */
export interface AgentOpenRequest {
  session_id: string;
  name: string | null;
  workspace_id: number;
  run_id: string | null;
  line: number | null;
  col: number | null;
  tab: string | null;
}

function readFollow(): boolean {
  try {
    return window.localStorage.getItem(FOLLOW_KEY) === "1";
  } catch {
    return false;
  }
}

interface AgentFollowState {
  follow: boolean;
  setFollow: (on: boolean) => void;
  /** The latest open request not shown because Follow is off. */
  prompt: AgentOpenRequest | null;
  setPrompt: (request: AgentOpenRequest | null) => void;
  connectOpen: boolean;
  setConnectOpen: (open: boolean) => void;
}

export const useAgentFollowStore = create<AgentFollowState>((set) => ({
  follow: readFollow(),
  setFollow: (on) => {
    try {
      window.localStorage.setItem(FOLLOW_KEY, on ? "1" : "0");
    } catch { /* private mode: the switch lasts for this page */ }
    set({ follow: on });
  },
  prompt: null,
  setPrompt: (request) => set({ prompt: request }),
  connectOpen: false,
  setConnectOpen: (open) => set({ connectOpen: open }),
}));

/** What a request shows, in a few words ("trend.rts line 12", "run in trend, Trades"). */
export function describeRequest(r: AgentOpenRequest): string {
  const name = r.name ?? "a portfolio";
  if (r.line) return `${name}, line ${r.line}`;
  if (r.run_id) return `a run of ${name}${r.tab ? `, ${r.tab[0].toUpperCase()}${r.tab.slice(1)}` : ""}`;
  return name;
}
