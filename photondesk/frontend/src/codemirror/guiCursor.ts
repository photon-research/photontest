// Where the owner's cursor is in each open RTS script, for the agent's view of
// Desk (gui_state), and showing a line an agent asked for (open_in_desk), also
// in a script whose editor mounts later. Module state like focusedEditor: one
// window, a few scripts.

import { EditorView, ViewPlugin } from "@codemirror/view";
import { jumpTo } from "./rts-lint";
import type { Text } from "@codemirror/state";

export const SELECTION_MAX_BYTES = 2048;

export interface ScriptCursor {
  line: number;
  col: number;
  selection: string | null;
}

const cursors = new Map<string, ScriptCursor>();
const views = new Map<string, EditorView>();
const pendingJumps = new Map<string, { line: number; col: number | null }>();

export function getScriptCursor(sessionId: string | null | undefined): ScriptCursor | null {
  return sessionId ? cursors.get(sessionId) ?? null : null;
}

/** The text cut to at most `maxBytes` UTF-8 bytes, never splitting a character. */
export function clipUtf8(text: string, maxBytes = SELECTION_MAX_BYTES): string {
  const encoder = new TextEncoder();
  if (encoder.encode(text).length <= maxBytes) return text;
  let bytes = 0;
  let out = "";
  for (const ch of text) {
    const size = encoder.encode(ch).length;
    if (bytes + size > maxBytes) break;
    bytes += size;
    out += ch;
  }
  return out;
}

export function cursorOf(doc: Text, from: number, to: number, head: number): ScriptCursor {
  const line = doc.lineAt(head);
  // Read at most what can be sent: a huge selection is never copied whole.
  const selected = from === to ? null : clipUtf8(doc.sliceString(from, Math.min(to, from + SELECTION_MAX_BYTES)));
  return { line: line.number, col: head - line.from + 1, selection: selected };
}

function showLine(view: EditorView, line: number, col: number | null) {
  // No column: select the whole line; a column: put the cursor there.
  jumpTo(view, { line, col: col ?? 1, end_line: line, end_col: col ?? 100_000 });
}

/** Show a script line now, or as soon as that script's editor mounts. */
export function requestScriptLine(sessionId: string, line: number, col: number | null = null): void {
  const view = views.get(sessionId);
  if (view?.dom.isConnected) showLine(view, line, col);
  else pendingJumps.set(sessionId, { line, col });
}

/** CodeMirror extension: remember this script's cursor and selection; show a requested line. */
export function guiCursorTracker(sessionId: string | undefined) {
  if (!sessionId) return [];
  return [
    EditorView.updateListener.of((update) => {
      if (!update.selectionSet && !update.docChanged && !update.focusChanged) return;
      const { from, to, head } = update.state.selection.main;
      cursors.set(sessionId, cursorOf(update.state.doc, from, to, head));
    }),
    ViewPlugin.define((view) => {
      views.set(sessionId, view);
      const pending = pendingJumps.get(sessionId);
      if (pending) {
        pendingJumps.delete(sessionId);
        // Not inside the view's construction: dispatching there is not allowed.
        queueMicrotask(() => { if (view.dom.isConnected) showLine(view, pending.line, pending.col); });
      }
      return { destroy() { if (views.get(sessionId) === view) views.delete(sessionId); } };
    }),
  ];
}
