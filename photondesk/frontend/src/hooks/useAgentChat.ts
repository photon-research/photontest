import { useEffect, useCallback, useRef, useMemo } from "react";
import { useAgentStore } from "@/stores/agentStore";
import type { AgentMessage } from "@/types/agent";

const EMPTY_MESSAGES: AgentMessage[] = [];

export interface UseAgentChatOptions {
  /** When false, history is not loaded on mount (e.g. a hidden agent panel). */
  enabled?: boolean;
}

export interface AgentChatState {
  messages: AgentMessage[];
  sending: boolean;
  /** Auto-scrolling container ref for the messages list. */
  scrollRef: React.RefObject<HTMLDivElement | null>;
  handleSend: (message: string) => void;
  handleStop: () => void;
  handleClear: () => void;
}

/**
 * Shared wiring for the one docked read-only copilot panel.
 */
export function useAgentChat(
  sessionId: string | null,
  { enabled = true }: UseAgentChatOptions = {},
): AgentChatState {
  const allMessages = useAgentStore((s) => s.messages);
  const messages = useMemo(
    () => (sessionId ? allMessages[sessionId] ?? EMPTY_MESSAGES : EMPTY_MESSAGES),
    [allMessages, sessionId],
  );
  const sending = useAgentStore((s) => s.sending);
  const loadHistory = useAgentStore((s) => s.loadHistory);
  const sendMessage = useAgentStore((s) => s.sendMessage);
  const stopWaiting = useAgentStore((s) => s.stopWaiting);
  const clearHistory = useAgentStore((s) => s.clearHistory);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (sessionId && enabled) {
      loadHistory(sessionId);
    }
  }, [sessionId, enabled, loadHistory]);

  // Auto-scroll to the bottom as messages stream in.
  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, sending]);

  const handleSend = useCallback(
    (message: string) => {
      if (!sessionId) return;
      sendMessage(sessionId, message);
    },
    [sessionId, sendMessage],
  );

  const handleStop = useCallback(() => {
    if (!sessionId) return;
    stopWaiting();
  }, [sessionId, stopWaiting]);

  const handleClear = useCallback(() => {
    if (!sessionId) return;
    clearHistory(sessionId);
  }, [sessionId, clearHistory]);

  return { messages, sending, scrollRef, handleSend, handleStop, handleClear };
}
