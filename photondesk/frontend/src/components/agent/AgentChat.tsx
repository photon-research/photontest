import ChatMessages from "./ChatMessages";
import ChatInput from "./ChatInput";
import type { AgentMessage } from "@/types/agent";

interface Props {
  messages: AgentMessage[];
  sending: boolean;
  scrollRef: React.RefObject<HTMLDivElement | null>;
  onSend: (message: string) => void;
  onStop: () => void;
  /** Wrapper applied around messages + input (e.g. "max-w-2xl mx-auto"). */
  innerClassName?: string;
  /** Classes for the input container (default matches the docked panel). */
  inputContainerClassName?: string;
}

/**
 * Shared agent-chat body (scrollable message list + input). De-duplicates the
 * Chat body for the one docked embedded copilot.
 */
export default function AgentChat({
  messages,
  sending,
  scrollRef,
  onSend,
  onStop,
  innerClassName,
  inputContainerClassName = "p-2 border-t border-slate-800",
}: Props) {
  return (
    <>
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div data-testid="agent-chat-inner" className={innerClassName}>
          <ChatMessages
            messages={messages}
            sending={sending}
            onExampleClick={onSend}
          />
        </div>
      </div>
      <div className={inputContainerClassName}>
        <div className={innerClassName}>
          <ChatInput onSend={onSend} disabled={sending} sending={sending} onStop={onStop} />
        </div>
      </div>
    </>
  );
}
