// Agents see and steer Desk (plan 5.2): this window reports what is on screen
// and answers an agent's chart-snapshot requests.

import { apiGet, apiPost } from "./client";

export interface GuiState {
  session_id: string | null;
  path: string | null;
  line: number | null;
  col: number | null;
  /** The selected script text, at most 2 KB (UTF-8). */
  selection: string | null;
  run_id: string | null;
  tab: string | null;
  period: string | null;
}

export interface AgentConnectInfo {
  /** The local MCP server's command line in this install. */
  command: string[];
  /** The owner's script folders (Desk library roots), passed as --data-root. */
  data_roots: string[];
}

export async function postGuiState(state: GuiState): Promise<void> {
  await apiPost("/agent/gui_state", state, { timeoutMs: 5_000 });
}

export async function uploadSnapshot(requestId: string, pngBase64: string): Promise<void> {
  await apiPost(`/agent/snapshots/${encodeURIComponent(requestId)}`, { png_base64: pngBase64 }, { timeoutMs: 30_000 });
}

export async function getAgentConnectInfo(): Promise<AgentConnectInfo> {
  return apiGet<AgentConnectInfo>("/agent/connect");
}
