import type { AgentMessage } from "@/types/agent";
import { Spinner } from "@/components/common/Loading";

interface Props {
  messages: AgentMessage[];
  sending: boolean;
  onExampleClick?: (prompt: string) => void;
}

const EXAMPLES = [
  "Explain this strategy",
  "What does this entry expression mean?",
  "Summarize the latest completed run",
];

export default function ChatMessages({ messages, sending, onExampleClick }: Props) {
  if (messages.length === 0 && !sending) {
    return <div className="h-full flex flex-col items-center justify-center gap-3 p-4">
      <span className="text-tiny text-slate-500 text-center">Ask about this strategy, expression, or latest results.</span>
      <div className="flex flex-col gap-1.5 w-full max-w-[220px]">
        {EXAMPLES.map((prompt) => <button key={prompt} type="button" data-testid="agent-example-prompt" onClick={() => onExampleClick?.(prompt)} className="rounded-md border border-slate-800 bg-slate-900/50 px-2.5 py-1.5 text-left text-tiny text-slate-400 hover:border-slate-700 hover:text-slate-200 cursor-pointer">{prompt}</button>)}
      </div>
    </div>;
  }
  return <div className="flex flex-col gap-2 p-2">
    {messages.map((message) => <div key={message.id} className={message.role === "user" ? "flex justify-end" : "flex justify-start"}>
      <div className={`max-w-[85%] rounded-lg px-2.5 py-1.5 text-tiny whitespace-pre-wrap ${message.role === "user" ? "bg-slate-800 text-slate-200" : "bg-indigo-950/50 border border-indigo-900/30 text-slate-300"}`}>{message.content}</div>
    </div>)}
    {sending && <div className="flex justify-start"><div className="rounded-lg px-2.5 py-1.5 bg-indigo-950/50 border border-indigo-900/30"><Spinner label="Waiting for provider…" /></div></div>}
  </div>;
}
