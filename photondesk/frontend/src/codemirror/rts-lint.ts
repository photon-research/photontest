// Live check for RTS: `photontest -check` 250 ms after an edit, shown inline,
// in the gutter and in the problems list. A stale answer (the text changed
// meanwhile) is dropped, and the request before it is aborted.

import { setDiagnostics, type Diagnostic } from "@codemirror/lint";
import { StateEffect, StateField, type Text } from "@codemirror/state";
import { Decoration, EditorView, ViewPlugin, type ViewUpdate } from "@codemirror/view";
import type { RtsCheckResult, RtsDiagnostic } from "@/types/rts";

export const RTS_CHECK_DELAY_MS = 250;

/** Editor offsets of a 1-based line/col span (end exclusive), clamped to the text. */
export function diagnosticRange(doc: Text, d: Pick<RtsDiagnostic, "line" | "col" | "end_line" | "end_col">) {
  const line = doc.line(Math.min(Math.max(d.line, 1), doc.lines));
  const from = Math.min(line.from + Math.max(d.col - 1, 0), line.to);
  const endLine = doc.line(Math.min(Math.max(d.end_line || d.line, d.line), doc.lines));
  let to = Math.min(endLine.from + Math.max(d.end_col - 1, 0), endLine.to);
  if (to <= from) to = from === line.to ? from : from + 1;
  return { from, to };
}

export function toCmDiagnostics(doc: Text, found: RtsDiagnostic[]): Diagnostic[] {
  return found
    .filter((d) => d.in_script)
    .map((d) => ({ ...diagnosticRange(doc, d), severity: d.severity, message: d.message, source: d.code }));
}

export type CheckRunner = (text: string, signal: AbortSignal) => Promise<RtsCheckResult>;

export interface CheckListener {
  /** A check started (true) or settled (false). */
  onChecking: (checking: boolean) => void;
  /** The answer for the text now in the editor. */
  onResult: (result: RtsCheckResult) => void;
  onError: (message: string) => void;
}

/** Window event that makes every open RTS editor check its script again (the default data changed). */
export const RTS_RECHECK_EVENT = "photondesk:default-data-changed";

export function rtsLiveCheck(run: CheckRunner, listener: CheckListener, delay = RTS_CHECK_DELAY_MS) {
  return ViewPlugin.fromClass(class {
    timer: ReturnType<typeof setTimeout> | null = null;
    controller: AbortController | null = null;

    // The check also depends on the default data (a script with no Import runs
    // on it): check again when it changes.
    readonly recheck = () => this.schedule(0);

    constructor(readonly view: EditorView) {
      this.schedule(0);
      window.addEventListener(RTS_RECHECK_EVENT, this.recheck);
    }

    update(update: ViewUpdate) {
      if (update.docChanged) this.schedule(delay);
    }

    schedule(ms: number) {
      if (this.timer) clearTimeout(this.timer);
      this.timer = setTimeout(() => { void this.check(); }, ms);
    }

    async check() {
      this.timer = null;
      this.controller?.abort();
      const controller = new AbortController();
      this.controller = controller;
      const doc = this.view.state.doc;
      listener.onChecking(true);
      try {
        const result = await run(doc.toString(), controller.signal);
        // Only the answer for the text on screen counts.
        if (controller.signal.aborted || this.view.state.doc !== doc) return;
        this.view.dispatch(setDiagnostics(this.view.state, toCmDiagnostics(doc, result.diagnostics)));
        listener.onResult(result);
      } catch (error) {
        if (controller.signal.aborted || this.view.state.doc !== doc) return;
        listener.onError(error instanceof Error ? error.message : String(error));
      } finally {
        if (this.controller === controller) {
          this.controller = null;
          listener.onChecking(false);
        }
      }
    }

    destroy() {
      window.removeEventListener(RTS_RECHECK_EVENT, this.recheck);
      if (this.timer) clearTimeout(this.timer);
      this.controller?.abort();
    }
  });
}

// --- Jump to a line and flash it -----------------------------------------

const flashEffect = StateEffect.define<number | null>();
const flashLine = Decoration.line({ class: "cm-rts-flash" });

const flashField = StateField.define({
  create: () => Decoration.none,
  update(deco, tr) {
    deco = deco.map(tr.changes);
    for (const e of tr.effects) {
      if (e.is(flashEffect)) {
        deco = e.value == null ? Decoration.none : Decoration.set([flashLine.range(e.value)]);
      }
    }
    return deco;
  },
  provide: (f) => EditorView.decorations.from(f),
});

export const rtsFlash = [flashField];

/** Select a diagnostic's span, scroll to it and flash its line. */
export function jumpTo(view: EditorView, d: Pick<RtsDiagnostic, "line" | "col" | "end_line" | "end_col">) {
  const { from, to } = diagnosticRange(view.state.doc, d);
  const lineStart = view.state.doc.lineAt(from).from;
  view.dispatch({
    selection: { anchor: from, head: to },
    effects: [flashEffect.of(lineStart), EditorView.scrollIntoView(from, { y: "center" })],
  });
  view.focus();
  setTimeout(() => { if (view.dom.isConnected) view.dispatch({ effects: flashEffect.of(null) }); }, 1200);
}
