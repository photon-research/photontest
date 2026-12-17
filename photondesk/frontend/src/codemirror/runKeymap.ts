import { keymap } from "@codemirror/view";
import { Prec } from "@codemirror/state";

const MOD: Record<string, string> = { ctrl: "Mod", meta: "Mod", shift: "Shift", alt: "Alt" };

export function toCmKey(combo: string): string {
  const parts = combo.toLowerCase().split("+").map((p) => p.trim());
  return parts.map((p) => {
    if (MOD[p]) return MOD[p];
    if (p === "enter") return "Enter";
    return p.length === 1 ? p : p.charAt(0).toUpperCase() + p.slice(1);
  }).join("-");
}

/** Bubbling DOM event raised by editors that do not know their session (B8). */
export const EDITOR_RUN_EVENT = "photondesk:editor-run";

export interface EditorAction { combo: string; run: () => void }

/** Highest-precedence keymap for app-level editor actions (run, palette, …). */
export function editorActionsKeymap(actions: EditorAction[]) {
  return Prec.highest(keymap.of(
    actions.filter((a) => a.combo).map((a) => ({
      key: toCmKey(a.combo), preventDefault: true, run: () => { a.run(); return true; },
    })),
  ));
}
