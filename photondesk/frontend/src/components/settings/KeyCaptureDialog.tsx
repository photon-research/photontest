// frontend/src/components/settings/KeyCaptureDialog.tsx
import { useState, useEffect, useCallback } from "react";

interface Props {
  open: boolean;
  currentKeys: string;
  label: string;
  onSave: (keys: string) => void;
  onCancel: () => void;
  validateKeys: (keys: string) => string | null;
}

function formatKeyEvent(e: KeyboardEvent): string | null {
  if (["Control", "Alt", "Shift", "Meta"].includes(e.key)) return null;
  const parts: string[] = [];
  if (e.altKey) parts.push("alt");
  if (e.ctrlKey || e.metaKey) parts.push("ctrl");
  if (e.shiftKey) parts.push("shift");
  parts.push(e.key.toLowerCase());
  return parts.join("+");
}

export function formatDisplay(keys: string): string {
  return keys
    .split("+")
    .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
    .join(" + ");
}

export default function KeyCaptureDialog({
  open, currentKeys, label, onSave, onCancel, validateKeys,
}: Props) {
  const [captured, setCaptured] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) { setCaptured(null); setError(null); }
  }, [open]);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const combo = formatKeyEvent(e);
      if (!combo) return;
      const validationError = validateKeys(combo);
      setError(validationError);
      setCaptured(combo);
    },
    [validateKeys]
  );

  useEffect(() => {
    if (!open) return;
    window.addEventListener("keydown", handleKeyDown, true);
    return () => window.removeEventListener("keydown", handleKeyDown, true);
  }, [open, handleKeyDown]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onCancel}>
      <div className="bg-slate-800 border border-slate-700 rounded-lg p-4 w-80 shadow-xl" onClick={(e) => e.stopPropagation()}>
        <h3 className="text-cozy font-semibold text-slate-200 mb-1">
          Set shortcut for &ldquo;{label}&rdquo;
        </h3>
        <p className="text-mini text-slate-400 mb-3">Press a key combination...</p>
        <div className="bg-slate-900 rounded p-3 text-center mb-3 min-h-[40px] flex items-center justify-center">
          {captured ? (
            <kbd className="text-snug font-mono text-slate-200">{formatDisplay(captured)}</kbd>
          ) : (
            <span className="text-tiny text-slate-500">Current: {formatDisplay(currentKeys)}</span>
          )}
        </div>
        {error && <p className="text-mini text-red-400 mb-2">{error}</p>}
        <div className="flex gap-2 justify-end">
          <button onClick={onCancel} className="px-3 py-1 text-tiny text-slate-400 hover:text-slate-200 cursor-pointer">Cancel</button>
          <button
            onClick={() => captured && !error && onSave(captured)}
            disabled={!captured || !!error}
            className="px-3 py-1 text-tiny bg-indigo-500 text-white rounded hover:bg-indigo-400 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
          >Save</button>
        </div>
      </div>
    </div>
  );
}
