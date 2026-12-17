// The RTS script editor: highlighting, autocomplete and hover docs from the
// language guide, a live check 250 ms after each edit (inline, in the gutter
// and in the problems list under the editor), Ctrl+S save and Ctrl+Enter run.

import { useEffect, useRef, useState } from "react";
import { EditorView, keymap, lineNumbers } from "@codemirror/view";
import { Compartment, EditorState, Prec, StateEffect } from "@codemirror/state";
import { defaultKeymap, indentWithTab } from "@codemirror/commands";
import { foldGutter } from "@codemirror/language";
import { autocompletion } from "@codemirror/autocomplete";
import { lintGutter } from "@codemirror/lint";
import { rtsLang, strategyCount } from "@/codemirror/rts-lang";
import { rtsCompletionSource, rtsHover } from "@/codemirror/rts-complete";
import { jumpTo, rtsFlash, rtsLiveCheck } from "@/codemirror/rts-lint";
import { focusTracker } from "@/codemirror/focusedEditor";
import { guiCursorTracker } from "@/codemirror/guiCursor";
import { editorBasics } from "@/codemirror/editorBasics";
import { editorActionsKeymap } from "@/codemirror/runKeymap";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";
import { useRtsScriptStore } from "@/stores/rtsScriptStore";
import type { RtsCheckResult, RtsDiagnostic } from "@/types/rts";

// Each script keeps its editor state (undo history, selection) while its tab is
// hidden: only the tab on screen is mounted.
const keptStates = new Map<string, EditorState>();

interface Props {
  /** Keeps this script's undo history across tab switches. */
  sessionId?: string;
  value: string;
  onChange: (text: string) => void;
  /** The script's .rts file: Include and relative data paths are checked from here. */
  originPath?: string | null;
  onRun?: () => void;
  onSave?: () => void;
  /** Each live check result (the session gates Test on the script's data source). */
  onCheckResult?: (result: RtsCheckResult) => void;
  onOpenPalette?: () => void;
  runKeys?: string;
  paletteKeys?: string;
  /** A past version: no edits and no check (set at mount). */
  readOnly?: boolean;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

const editorChrome = EditorView.theme({
  "&": { fontSize: "11px", height: "100%" },
  ".cm-scroller": { overflow: "auto" },
  ".cm-content": { fontFamily: "monospace" },
  ".cm-focused": { outline: "1px solid #6366f1" },
  ".cm-rts-flash": { backgroundColor: "rgba(250, 204, 21, 0.22)" },
  ".cm-rts-hover": { padding: "4px 8px", maxWidth: "460px", fontSize: "11px", lineHeight: "1.45" },
  ".cm-rts-hover-title": { fontFamily: "monospace", fontWeight: "600", marginBottom: "2px" },
  ".cm-rts-hover-doc": { opacity: "0.85" },
});

export default function RtsSourceEditor({
  sessionId,
  value,
  onChange,
  originPath = null,
  onRun,
  onSave,
  onCheckResult,
  onOpenPalette,
  runKeys,
  paletteKeys,
  readOnly = false,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<EditorView | null>(null);
  const lastDispatchedRef = useRef(value);
  const callbacks = useRef({ onChange, onRun, onSave, onOpenPalette, onCheckResult });
  callbacks.current = { onChange, onRun, onSave, onOpenPalette, onCheckResult };
  const originPathRef = useRef(originPath);
  originPathRef.current = originPath;
  const actionsCompartment = useRef(new Compartment()).current;
  const themeCompartment = useRef(new Compartment()).current;
  const theme = useThemeStore((s) => s.theme);
  const reference = useRtsScriptStore((s) => s.reference);
  const referenceRef = useRef(reference);
  referenceRef.current = reference;

  const [result, setResult] = useState<RtsCheckResult | null>(null);
  const [checking, setChecking] = useState(!readOnly);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [strategies, setStrategies] = useState(() => strategyCount(value));

  useEffect(() => { void useRtsScriptStore.getState().loadReference(); }, []);

  const buildActions = () =>
    editorActionsKeymap([
      { combo: runKeys ?? "", run: () => callbacks.current.onRun?.() },
      { combo: paletteKeys ?? "", run: () => callbacks.current.onOpenPalette?.() },
    ]);

  useEffect(() => {
    if (!containerRef.current) return;
    const getRef = () => referenceRef.current;
    const extensions = [
      ...(readOnly ? [EditorState.readOnly.of(true), EditorView.editable.of(false)] : []),
      lineNumbers(),
      ...(readOnly ? [] : [lintGutter()]),
      foldGutter(),
      rtsLang(),
      rtsFlash,
      rtsHover(getRef),
      ...(readOnly ? [] : [
        autocompletion({ override: [rtsCompletionSource(getRef)] }),
        rtsLiveCheck(
          (text, signal) => useRtsScriptStore.getState().check(text, originPathRef.current, signal),
          {
            onChecking: setChecking,
            onResult: (r) => { setResult(r); setCheckError(null); callbacks.current.onCheckResult?.(r); },
            onError: setCheckError,
          },
        ),
        Prec.highest(keymap.of([
          { key: "Mod-s", preventDefault: true, run: () => { callbacks.current.onSave?.(); return true; } },
          { key: "Mod-Enter", preventDefault: true, run: () => { callbacks.current.onRun?.(); return true; } },
        ])),
      ]),
      focusTracker(),
      guiCursorTracker(sessionId),
      themeCompartment.of(editorTheme(theme)),
      actionsCompartment.of(buildActions()),
      editorBasics(),
      keymap.of([...defaultKeymap, indentWithTab]),
      EditorView.updateListener.of((update) => {
        if (!update.docChanged) return;
        const text = update.state.doc.toString();
        lastDispatchedRef.current = text;
        setStrategies(strategyCount(text));
        callbacks.current.onChange(text);
      }),
      editorChrome,
    ];
    const kept = sessionId ? keptStates.get(sessionId) : undefined;
    const state = kept && kept.doc.toString() === value
      ? kept.update({ effects: StateEffect.reconfigure.of(extensions) }).state
      : EditorState.create({ doc: value, extensions });
    const view = new EditorView({ state, parent: containerRef.current });
    viewRef.current = view;
    return () => {
      if (sessionId && !readOnly) keptStates.set(sessionId, view.state);
      view.destroy();
      viewRef.current = null;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // A new text from outside (Load theirs, Restore) replaces the document as one
  // undoable change, so the script keeps its own undo history.
  useEffect(() => {
    if (value === lastDispatchedRef.current) return;
    const view = viewRef.current;
    if (!view) return;
    lastDispatchedRef.current = value;
    if (value !== view.state.doc.toString()) {
      view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: value } });
    }
  }, [value]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: actionsCompartment.reconfigure(buildActions()) });
  }, [runKeys, paletteKeys]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    viewRef.current?.dispatch({ effects: themeCompartment.reconfigure(editorTheme(theme)) });
  }, [theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const jump = (d: RtsDiagnostic) => {
    if (viewRef.current) jumpTo(viewRef.current, d);
  };

  // Robustness: a click on a script number shows it here.
  useEffect(() => {
    if (!sessionId) return;
    const handler = (e: Event) => {
      const d = (e as CustomEvent<{ sessionId?: string; line: number; col: number; end_line: number; end_col: number }>).detail;
      if (d?.sessionId === sessionId && viewRef.current) jumpTo(viewRef.current, d);
    };
    window.addEventListener("photondesk:rts-jump", handler);
    return () => window.removeEventListener("photondesk:rts-jump", handler);
  }, [sessionId]);

  const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;

  return (
    <div className="h-full flex flex-col">
      <div ref={containerRef} data-testid="rts-source-editor" className="flex-1 min-h-0 overflow-hidden" />
      {!readOnly && (
        <div className="border-t border-slate-700 bg-slate-900/60" data-testid="rts-problems">
          <div className="flex items-center whitespace-pre px-2 py-0.5 text-mini text-slate-400" data-testid="rts-problems-header">
            {checkError ? (
              <span className="text-warning">Check unavailable: {checkError}</span>
            ) : result ? (
              <>
                <span className={result.errors ? "text-negative font-medium" : ""}>{plural(result.errors, "error")}</span>
                <span>{" · "}</span>
                <span className={result.warnings ? "text-warning" : ""}>{plural(result.warnings, "warning")}</span>
                {result.errors === 0 && (<><span>{" · "}</span><span className="text-positive font-medium">ok</span></>)}
              </>
            ) : (
              <span>Checking…</span>
            )}
            <span>{" · "}</span>
            <span>{strategies === 1 ? "1 strategy" : `${strategies} strategies`}</span>
            {checking && result && <span className="ml-auto text-slate-500">checking…</span>}
          </div>
          {result && result.diagnostics.length > 0 && (
            <ul className="max-h-28 overflow-y-auto pb-0.5" aria-label="Problems">
              {result.diagnostics.map((d, i) => {
                const where = d.in_script ? `${d.line}:${d.col}` : `${fileName(d.file)} ${d.line}:${d.col}`;
                return (
                  <li key={i}>
                    <button
                      type="button"
                      onClick={() => d.in_script && jump(d)}
                      disabled={!d.in_script}
                      title={d.in_script ? `Go to line ${d.line}` : `In ${d.file}`}
                      data-testid="rts-problem"
                      className={`w-full text-left px-2 py-px text-mini flex items-baseline gap-2 text-slate-300 enabled:hover:bg-slate-800 enabled:cursor-pointer focus:outline-none focus:ring-1 focus:ring-indigo-500`}
                    >
                      <span className={`w-12 flex-shrink-0 font-medium ${d.severity === "error" ? "text-negative" : "text-warning"}`}>
                        {d.severity === "error" ? "Error" : "Warning"}
                      </span>
                      <span className="w-14 flex-shrink-0 tabular-nums text-slate-500">{where}</span>
                      <span className="min-w-0">{d.message}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
