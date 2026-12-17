import { create } from "zustand";
import type { AgentMessage } from "@/types/agent";
import * as agentApi from "@/api/agent";

interface AgentState {
  messages: Record<string, AgentMessage[]>;
  sending: boolean;
  activeSessionId: string | null;
  setActiveSession: (sessionId: string | null) => void;
  loadHistory: (sessionId: string) => Promise<void>;
  sendMessage: (sessionId: string, message: string) => Promise<void>;
  stopWaiting: () => void;
  clearHistory: (sessionId: string) => Promise<void>;
}

let activeRequest: AbortController | null = null;

function errorMessage(sessionId: string, content: string): AgentMessage {
  return { id: `error-${Date.now()}`, session_id: sessionId, role: "assistant", content, created_at: new Date().toISOString() };
}

export const useAgentStore = create<AgentState>((set) => ({
  messages: {},
  sending: false,
  activeSessionId: null,
  setActiveSession: (sessionId) => set((state) => state.activeSessionId === sessionId ? state : { activeSessionId: sessionId }),
  loadHistory: async (sessionId) => {
    try {
      const history = await agentApi.getAgentHistory(sessionId);
      set((state) => ({ messages: { ...state.messages, [sessionId]: history } }));
    } catch { /* unavailable copilot leaves the workbench untouched */ }
  },
  sendMessage: async (sessionId, message) => {
    const user: AgentMessage = { id: `temp-${Date.now()}`, session_id: sessionId, role: "user", content: message, created_at: new Date().toISOString() };
    const controller = new AbortController();
    activeRequest = controller;
    set((state) => ({ sending: true, activeSessionId: sessionId, messages: { ...state.messages, [sessionId]: [...(state.messages[sessionId] ?? []), user] } }));
    try {
      const response = await agentApi.sendAgentMessage(sessionId, message, { signal: controller.signal, timeoutMs: 0 });
      set((state) => ({ messages: { ...state.messages, [sessionId]: [...(state.messages[sessionId] ?? []).filter((item) => item.id !== user.id), { ...user, id: `user-${response.message.id}` }, response.message] } }));
    } catch (error) {
      if (!controller.signal.aborted) {
        set((state) => ({ messages: { ...state.messages, [sessionId]: [...(state.messages[sessionId] ?? []), errorMessage(sessionId, "The copilot request failed. Please try again after the prior turn finishes.")] } }));
      }
    } finally {
      if (activeRequest === controller) {
        activeRequest = null;
        set({ sending: false });
      }
    }
  },
  stopWaiting: () => {
    activeRequest?.abort();
    activeRequest = null;
    set({ sending: false });
  },
  clearHistory: async (sessionId) => {
    await agentApi.clearAgentHistory(sessionId);
    set((state) => ({ messages: { ...state.messages, [sessionId]: [] } }));
  },
}));
