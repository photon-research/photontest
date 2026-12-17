import { useEffect } from "react";

interface ShortcutMap {
  [key: string]: () => void;
}

/** The "modifier+key" combo of a key event, as shortcut maps store it. */
export function comboFromEvent(e: { altKey: boolean; ctrlKey: boolean; metaKey: boolean; shiftKey: boolean; key: string }): string {
  const parts: string[] = [];
  if (e.altKey) parts.push("alt");
  if (e.ctrlKey || e.metaKey) parts.push("ctrl");
  if (e.shiftKey) parts.push("shift");
  parts.push(e.key.toLowerCase());
  return parts.join("+");
}

/**
 * Registers global keyboard shortcuts.
 * Keys are formatted as "modifier+key" (e.g., "alt+1", "ctrl+k").
 * Shortcuts are ignored when the user is typing in an input/textarea.
 */
export function useKeyboardShortcuts(shortcuts: ShortcutMap) {
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      // Don't intercept when typing in inputs
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || (e.target as HTMLElement)?.isContentEditable) {
        return;
      }

      const combo = comboFromEvent(e);

      const action = shortcuts[combo];
      if (action) {
        e.preventDefault();
        action();
      }
    };

    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [shortcuts]);
}
