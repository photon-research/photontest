// "Connect your agent" (G6): copyable lines that add this install's MCP server
// to Claude Code, Codex or another MCP client, example prompts, and the
// "Follow the agent" switch.

import { useEffect, useState } from "react";
import { getAgentConnectInfo, type AgentConnectInfo } from "@/api/agentGui";
import { useAgentFollowStore } from "@/stores/agentFollowStore";
import { claudeCodeLine, codexConfig, EXAMPLE_PROMPTS, genericMcpConfig } from "./agentConnect";

type Client = "claude" | "codex" | "other";
const CLIENTS: { id: Client; label: string; hint: string }[] = [
  { id: "claude", label: "Claude Code", hint: "Run this once in a terminal:" },
  { id: "codex", label: "Codex", hint: "Add this to ~/.codex/config.toml:" },
  { id: "other", label: "Other MCP", hint: "Most MCP clients take this JSON:" },
];

function CopyBlock({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };
  return (
    <div className="relative">
      <pre data-testid="agent-connect-line" className="overflow-x-auto whitespace-pre-wrap break-all rounded border border-slate-700 bg-slate-950 p-2 pr-16 font-mono text-mini text-slate-200">{text}</pre>
      <button
        type="button"
        onClick={copy}
        aria-label={`Copy ${label}`}
        className="absolute right-1 top-1 min-h-[32px] rounded bg-slate-700 px-2 text-mini text-slate-100 hover:bg-slate-600 cursor-pointer"
      >
        {copied ? "Copied" : "Copy"}
      </button>
    </div>
  );
}

export function FollowSwitch() {
  const follow = useAgentFollowStore((s) => s.follow);
  const setFollow = useAgentFollowStore((s) => s.setFollow);
  return (
    <label className="flex min-h-[40px] cursor-pointer items-center gap-2 text-tiny text-slate-200">
      <input
        type="checkbox"
        role="switch"
        aria-checked={follow}
        checked={follow}
        onChange={(e) => setFollow(e.target.checked)}
        data-testid="follow-agent"
        className="h-5 w-5 accent-indigo-500"
      />
      <span>
        Follow the agent
        <span className="block text-mini text-slate-400">Open what an agent opens or runs right away.</span>
      </span>
    </label>
  );
}

export default function AgentConnectDialog() {
  const open = useAgentFollowStore((s) => s.connectOpen);
  const setOpen = useAgentFollowStore((s) => s.setConnectOpen);
  const [info, setInfo] = useState<AgentConnectInfo | null>(null);
  const [error, setError] = useState(false);
  const [client, setClient] = useState<Client>("claude");

  useEffect(() => {
    if (!open || info) return;
    getAgentConnectInfo().then(setInfo).catch(() => setError(true));
  }, [open, info]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, setOpen]);

  if (!open) return null;
  const current = CLIENTS.find((c) => c.id === client)!;
  const text = info && (client === "claude" ? claudeCodeLine(info) : client === "codex" ? codexConfig(info) : genericMcpConfig(info));

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-2" onClick={() => setOpen(false)}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Connect your agent"
        data-testid="agent-connect-dialog"
        onClick={(e) => e.stopPropagation()}
        className="max-h-[95vh] w-[560px] max-w-full overflow-y-auto rounded-lg border border-slate-700 bg-slate-800 p-4 shadow-xl"
      >
        <div className="mb-1 flex items-center">
          <h3 className="text-cozy font-semibold text-slate-200">Connect your agent</h3>
          <button type="button" onClick={() => setOpen(false)} aria-label="Close" className="ml-auto min-h-[32px] min-w-[32px] rounded text-slate-400 hover:bg-slate-700 cursor-pointer">✕</button>
        </div>
        <p className="mb-3 text-mini text-slate-400">
          Your agent gets PhotonTest's tools: it can write, check and run scripts, see what you have open here,
          show you a line or a run, and look at a run's charts.
        </p>
        <div role="tablist" aria-label="Agent" className="mb-2 flex gap-1">
          {CLIENTS.map((c) => (
            <button
              key={c.id}
              type="button"
              role="tab"
              aria-selected={client === c.id}
              onClick={() => setClient(c.id)}
              className={`min-h-[36px] rounded px-3 text-tiny cursor-pointer ${client === c.id ? "bg-indigo-600 text-white" : "bg-slate-700 text-slate-300 hover:bg-slate-600"}`}
            >
              {c.label}
            </button>
          ))}
        </div>
        <p className="mb-1 text-mini text-slate-400">{current.hint}</p>
        {error ? (
          <p className="text-mini text-warning">Could not read this install's details.</p>
        ) : text ? (
          <CopyBlock text={text} label={current.label} />
        ) : (
          <p className="text-mini text-slate-500">Loading…</p>
        )}
        {info && info.data_roots.length === 0 && (
          <p className="mt-1 text-mini text-slate-400">No script folders yet: the agent works in ./data and ~/data. Add a folder with New RTS script to include it.</p>
        )}
        <h4 className="mb-1 mt-3 text-tiny font-semibold text-slate-300">Try asking</h4>
        <ul className="space-y-1" data-testid="agent-example-prompts">
          {EXAMPLE_PROMPTS.map((p) => (
            <li key={p} className="rounded bg-slate-900/60 px-2 py-1 text-mini text-slate-300">“{p}”</li>
          ))}
        </ul>
        <div className="mt-3 border-t border-slate-700 pt-2">
          <FollowSwitch />
        </div>
      </div>
    </div>
  );
}
