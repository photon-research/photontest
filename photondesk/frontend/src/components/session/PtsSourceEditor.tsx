import { useRef, useEffect } from "react";
import { EditorView, keymap, lineNumbers } from "@codemirror/view";
import { EditorState, Compartment, Prec } from "@codemirror/state";
import { defaultKeymap, indentWithTab } from "@codemirror/commands";
import { foldGutter } from "@codemirror/language";
import { EditorSelection } from "@codemirror/state";
import { photontestPtsLang } from "@/codemirror/photontest-pts-lang";
import { focusTracker } from "@/codemirror/focusedEditor";
import { editorBasics } from "@/codemirror/editorBasics";
import { editorActionsKeymap } from "@/codemirror/runKeymap";
import { editorTheme } from "@/codemirror/editorTheme";
import { ptsDiagnosticLine } from "@/codemirror/ptsDiagnosticLocation";
import { useThemeStore } from "@/stores/themeStore";
import type { SessionDiagnostic } from "@/types/session";

interface Props {
  value: string;
  onChange: (text: string) => void;
  diagnostics: SessionDiagnostic[];
  onRun?: () => void;
  onOpenPalette?: () => void;
  runKeys?: string;
  paletteKeys?: string;
  /** Show a past version: no edits (set at mount). */
  readOnly?: boolean;
  /** Plain text without the PTS language (authored RTS; set at mount). */
  plainText?: boolean;
}

export default function PtsSourceEditor({
  value,
  onChange,
  diagnostics,
  onRun,
  onOpenPalette,
  runKeys,
  paletteKeys,
  readOnly = false,
  plainText = false,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<EditorView | null>(null);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  const onRunRef = useRef(onRun);
  onRunRef.current = onRun;
  const onPaletteRef = useRef(onOpenPalette);
  onPaletteRef.current = onOpenPalette;
  const lastDispatchedRef = useRef(value);
  const actionsCompartment = useRef(new Compartment()).current;
  const themeCompartment = useRef(new Compartment()).current;
  const theme = useThemeStore((s) => s.theme);

  const buildActions = () =>
    editorActionsKeymap([
      { combo: runKeys ?? "", run: () => onRunRef.current?.() },
      { combo: paletteKeys ?? "", run: () => onPaletteRef.current?.() },
    ]);

  useEffect(() => {
    if (!containerRef.current) return;
    const state = EditorState.create({
      doc: value,
      extensions: [
        ...(readOnly ? [EditorState.readOnly.of(true), EditorView.editable.of(false)] : []),
        lineNumbers(),
        foldGutter(),
        ...(plainText ? [] : [photontestPtsLang()]),
        focusTracker(),
        themeCompartment.of(editorTheme(theme)),
        // Ctrl+Enter runs from any script editor (as in RTS), next to the global Run key.
        ...(readOnly ? [] : [Prec.highest(keymap.of([
          { key: "Mod-Enter", preventDefault: true, run: () => { onRunRef.current?.(); return true; } },
        ]))]),
        actionsCompartment.of(buildActions()),
        editorBasics(),
        keymap.of([...defaultKeymap, indentWithTab]),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            const text = update.state.doc.toString();
            lastDispatchedRef.current = text;
            onChangeRef.current(text);
          }
        }),
        EditorView.theme({
          "&": { fontSize: "11px", height: "100%" },
          ".cm-scroller": { overflow: "auto" },
          ".cm-content": { fontFamily: "monospace" },
          ".cm-focused": { outline: "1px solid #6366f1" },
        }),
      ],
    });
    const view = new EditorView({ state, parent: containerRef.current });
    viewRef.current = view;
    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (value === lastDispatchedRef.current) return;
    const view = viewRef.current;
    if (!view) return;
    const current = view.state.doc.toString();
    if (value !== current) {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: value },
      });
    }
  }, [value]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: actionsCompartment.reconfigure(buildActions()) });
  }, [runKeys, paletteKeys]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    viewRef.current?.dispatch({ effects: themeCompartment.reconfigure(editorTheme(theme)) });
  }, [theme]); // eslint-disable-line react-hooks/exhaustive-deps

  // X6: interactive (click-to-jump) diagnostics. Resolve each diagnostic's
  // config-path to a source line and, when resolvable, render the row as a
  // button that scrolls/selects that line in the editor.
  const jumpToLine = (line: number) => {
    const view = viewRef.current;
    if (!view) return;
    if (line < 1 || line > view.state.doc.lines) return;
    const target = view.state.doc.line(line);
    view.dispatch({
      selection: EditorSelection.range(target.from, target.to),
      scrollIntoView: true,
    });
    view.focus();
  };

  const errors = diagnostics.filter((d) => d.level === "error");
  const warnings = diagnostics.filter((d) => d.level === "warning");

  const renderRow = (d: SessionDiagnostic, key: string, tone: "error" | "warning") => {
    const line = ptsDiagnosticLine(value, d);
    const toneClass =
      tone === "error" ? "text-red-400 bg-red-900/20" : "text-amber-400 bg-amber-900/20";
    if (line !== null) {
      return (
        <button
          key={key}
          type="button"
          onClick={() => jumpToLine(line)}
          title={`Jump to line ${line}`}
          className={`w-full text-left px-2 py-0.5 text-mini ${toneClass} hover:underline focus:outline-none focus:ring-1 focus:ring-indigo-500 flex items-center gap-1`}
        >
          <span className="text-slate-500 tabular-nums">L{line}</span>
          <span>{d.message}</span>
        </button>
      );
    }
    return (
      <div key={key} className={`px-2 py-0.5 text-mini ${toneClass}`}>
        {d.message}
      </div>
    );
  };

  return (
    <div className="h-full flex flex-col">
      <div ref={containerRef} data-testid="pts-source-editor" className="flex-1 overflow-hidden" />
      {(errors.length > 0 || warnings.length > 0) && (
        <div className="border-t border-slate-700 max-h-24 overflow-y-auto">
          {errors.map((d, i) => renderRow(d, `e-${i}`, "error"))}
          {warnings.map((d, i) => renderRow(d, `w-${i}`, "warning"))}
        </div>
      )}
    </div>
  );
}
