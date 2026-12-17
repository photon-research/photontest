// The two Run keys, said the same way everywhere: Ctrl+Enter inside an editor
// (fixed) and the rebindable global Run shortcut (Ctrl+Shift+Enter by default).
import { formatKeysForDisplay, useShortcutStore } from "@/stores/shortcutStore";

export const EDITOR_RUN_KEYS = "Ctrl+Enter";

/** "Ctrl+Enter in the editor, Ctrl+Shift+Enter anywhere" with the current global binding. */
export function runKeysText(globalKeys = useShortcutStore.getState().getKeys("run")): string {
  const global = formatKeysForDisplay(globalKeys);
  return global ? `${EDITOR_RUN_KEYS} in the editor, ${global} anywhere` : `${EDITOR_RUN_KEYS} in the editor`;
}

/** The empty-results hint of a script. */
export function runHint(rts = false): string {
  return `Press ${rts ? "Test" : "Run"} (${runKeysText()}) to backtest the script.`;
}
