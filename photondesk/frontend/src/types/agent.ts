export interface AgentMessage {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export interface AgentChatResponse {
  message: AgentMessage;
}
