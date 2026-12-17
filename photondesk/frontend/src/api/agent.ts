import { apiGet, apiPost, apiDelete, type RequestOptions } from "./client";
import type { AgentMessage, AgentChatResponse } from "@/types/agent";

export async function sendAgentMessage(
  sessionId: string,
  message: string,
  requestOptions?: RequestOptions,
): Promise<AgentChatResponse> {
  return apiPost<AgentChatResponse>(
    `/sessions/${sessionId}/agent/chat`,
    { message },
    requestOptions,
  );
}

export async function getAgentHistory(
  sessionId: string,
): Promise<AgentMessage[]> {
  return apiGet<AgentMessage[]>(`/sessions/${sessionId}/agent/history`);
}

export async function clearAgentHistory(
  sessionId: string,
): Promise<void> {
  await apiDelete(`/sessions/${sessionId}/agent/history`);
}


export interface EmbeddedAgentCapability {
  status: "disabled" | "blocked" | "ready";
  reason_code: string;
  provider: string | null;
  model: string | null;
}

export const getEmbeddedAgentCapability = () =>
  apiGet<EmbeddedAgentCapability>("/sessions/agent/capability");
