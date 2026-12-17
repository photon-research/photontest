import { useEffect } from "react";
import { Trash2, X } from "lucide-react";
import AgentChat from "@/components/agent/AgentChat";
import { useAgentChat } from "@/hooks/useAgentChat";
import { useAgentStore } from "@/stores/agentStore";

interface Props {
  visible: boolean;
  onToggle: () => void;
  sessionId: string | null;
  sessionName?: string | null;
}

export default function AgentPanel({ visible, onToggle, sessionId, sessionName = null }: Props) {
  const setActiveSession = useAgentStore((s) => s.setActiveSession);
  const { messages, sending, scrollRef, handleSend, handleStop, handleClear } =
    useAgentChat(sessionId, { enabled: visible });

  // The docked panel tracks the active session so the store can route events.
  useEffect(() => {
    setActiveSession(sessionId);
  }, [sessionId, setActiveSession]);

  if (!visible) return null;

  return (
    <div
      data-testid="agent-panel"
      className="w-[260px] min-w-[260px] bg-slate-900 border-l border-slate-700 flex flex-col"
    >
      <div className="px-3 py-2 flex justify-between items-center border-b border-slate-800">
        <div className="min-w-0">
          <div className="text-tiny font-semibold text-slate-400">Agent</div>
          <div className="mt-0.5 truncate text-mini text-slate-500">
            {sessionId ? `Attached to ${sessionName ?? "the open script"}` : "No script open"}
          </div>
        </div>
        <div className="flex gap-1">
          {sessionId && messages.length > 0 && (
            <button
              title="Clear history"
              aria-label="Clear history"
              onClick={handleClear}
              className="text-slate-500 hover:text-slate-300 cursor-pointer inline-flex"
            >
              <Trash2 size={13} />
            </button>
          )}
          <button
            title="Close panel"
            aria-label="Close panel"
            onClick={onToggle}
            className="text-slate-500 hover:text-slate-300 cursor-pointer inline-flex"
          >
            <X size={13} />
          </button>
        </div>
      </div>

      {!sessionId ? (
        <div className="flex-1 flex items-center justify-center p-4">
          <span className="text-tiny text-slate-500 text-center">
            Open a portfolio test to start chatting with the agent
          </span>
        </div>
      ) : (
        <>
          <div className="px-3 py-1.5 border-b border-slate-800 text-micro text-slate-500">
            Chat text and this session summary go to the configured provider. History stays local. Stop waiting does not cancel provider work.
          </div>
          <AgentChat
            messages={messages}
            sending={sending}
            scrollRef={scrollRef}
            onSend={handleSend}
            onStop={handleStop}
          />
        </>
      )}
    </div>
  );
}
