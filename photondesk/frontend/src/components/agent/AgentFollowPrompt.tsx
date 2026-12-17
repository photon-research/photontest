// An agent asked to show something while "Follow the agent" is off: offer it.

import { useAgentFollowStore, describeRequest } from "@/stores/agentFollowStore";
import { openAgentRequest } from "@/hooks/useAgentFollow";

export default function AgentFollowPrompt({ onOpen = openAgentRequest }: { onOpen?: typeof openAgentRequest }) {
  const prompt = useAgentFollowStore((s) => s.prompt);
  const setPrompt = useAgentFollowStore((s) => s.setPrompt);
  if (!prompt) return null;
  return (
    <div
      role="status"
      data-testid="agent-open-prompt"
      className="fixed bottom-16 right-3 z-50 flex max-w-[calc(100vw-1.5rem)] items-center gap-2 rounded-lg border border-indigo-500/60 bg-slate-800 px-3 py-2 text-tiny text-slate-200 shadow-xl"
    >
      <span className="min-w-0">Your agent wants to show you {describeRequest(prompt)}.</span>
      <button
        type="button"
        onClick={() => { setPrompt(null); void onOpen(prompt); }}
        className="min-h-[36px] rounded bg-indigo-600 px-3 text-white hover:bg-indigo-500 cursor-pointer"
      >
        Show
      </button>
      <button
        type="button"
        onClick={() => setPrompt(null)}
        aria-label="Dismiss"
        className="min-h-[36px] min-w-[36px] rounded text-slate-400 hover:bg-slate-700 cursor-pointer"
      >
        ✕
      </button>
    </div>
  );
}
