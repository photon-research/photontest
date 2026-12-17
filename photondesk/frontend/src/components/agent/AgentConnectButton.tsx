// Footer entry to "Connect your agent"; the dot shows Follow the agent is on.

import { useAgentFollowStore } from "@/stores/agentFollowStore";

export default function AgentConnectButton() {
  const follow = useAgentFollowStore((s) => s.follow);
  const setOpen = useAgentFollowStore((s) => s.setConnectOpen);
  return (
    <button
      type="button"
      onClick={() => setOpen(true)}
      title={follow ? "Connect your agent (following the agent)" : "Connect your agent"}
      aria-label="Connect your agent"
      data-testid="agent-connect-button"
      className="flex h-6 shrink-0 items-center gap-1.5 border-l border-t border-slate-800 bg-slate-900 px-3 text-tiny text-slate-400 hover:text-slate-200 cursor-pointer"
    >
      {follow && <span className="h-1.5 w-1.5 rounded-full bg-indigo-400" aria-hidden="true" />}
      Connect agent
    </button>
  );
}
