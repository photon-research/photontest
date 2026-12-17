import { EditorView, ViewPlugin } from "@codemirror/view";

/**
 * Tracks the most-recently focused PhotonTest expression / source editor so a
 * passive panel (the Expression Reference, common-pattern inserts) can drop a
 * token into wherever the user was last typing.
 *
 * Editors opt in with the {@link focusTracker} extension; the reference panel
 * calls {@link insertIntoFocusedEditor}. Module-level singleton (matches the
 * single-window assumption used elsewhere in the app); never holds a view past
 * its destroy() because the tracker clears itself on `destroy`.
 */
let focused: EditorView | null = null;

/** Record `view` as the active insertion target (called on focus). */
export function registerFocusedEditor(view: EditorView): void {
  focused = view;
}

/**
 * Forget the focused editor. With no argument, clears unconditionally; with a
 * `view`, clears only when that view is the current one (so a destroyed editor
 * doesn't wipe a sibling that grabbed focus after it).
 */
export function clearFocusedEditor(view?: EditorView): void {
  if (view === undefined || focused === view) focused = null;
}

/** The current insertion target, or null when nothing is focused. */
export function getFocusedEditor(): EditorView | null {
  return focused;
}

/**
 * Insert `text` at the cursor of the focused editor, replacing any selection,
 * then move the cursor past it and refocus. Returns false when there is no
 * focused editor (the caller can surface a hint).
 */
export function insertIntoFocusedEditor(text: string): boolean {
  const view = focused;
  if (!view) return false;
  const { from, to } = view.state.selection.main;
  view.dispatch({
    changes: { from, to, insert: text },
    selection: { anchor: from + text.length },
    scrollIntoView: true,
  });
  view.focus();
  return true;
}

/**
 * CodeMirror extension that registers a view as the insertion target while it
 * is focused and clears it when destroyed. Add to every editable expression /
 * source editor.
 */
export function focusTracker() {
  return [
    EditorView.domEventHandlers({
      focus: (_event, view) => {
        registerFocusedEditor(view);
        return false;
      },
    }),
    ViewPlugin.define((view) => {
      if (view.hasFocus) registerFocusedEditor(view);
      return {
        update(update) {
          if (update.focusChanged && update.view.hasFocus) {
            registerFocusedEditor(update.view);
          }
        },
        destroy() {
          clearFocusedEditor(view);
        },
      };
    }),
  ];
}
