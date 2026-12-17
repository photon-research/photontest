import { useState, useCallback } from "react";

interface Props {
  onSend: (message: string) => void;
  disabled: boolean;
  sending?: boolean;
  onStop?: () => void;
}

export default function ChatInput({ onSend, disabled, sending = false, onStop }: Props) {
  const [text, setText] = useState("");

  const handleSend = useCallback(() => {
    const trimmed = text.trim();
    if (!trimmed) return;
    onSend(trimmed);
    setText("");
  }, [text, onSend]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend],
  );

  return (
    <div className="flex gap-1.5">
      <input
        type="text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Ask agent..."
        disabled={disabled}
        className="flex-1 bg-slate-950 border border-slate-700 rounded-md px-2 py-1.5 text-tiny text-slate-300 placeholder-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-50"
      />
      {sending && onStop ? (
        <button
          onClick={onStop}
          title="Stop waiting (the provider turn may still finish)"
          className="px-2 py-1.5 bg-red-700 hover:bg-red-600 rounded-md text-mini font-medium text-white transition-colors cursor-pointer"
        >
          Stop waiting
        </button>
      ) : (
        <button
          onClick={handleSend}
          disabled={disabled || !text.trim()}
          className="px-2 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 disabled:text-slate-500 rounded-md text-mini font-medium text-white transition-colors cursor-pointer"
        >
          Send
        </button>
      )}
    </div>
  );
}
