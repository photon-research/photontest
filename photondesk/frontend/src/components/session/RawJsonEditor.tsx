import { useRef, useEffect } from "react";
import { EditorView, keymap, lineNumbers } from "@codemirror/view";
import { EditorState, Compartment } from "@codemirror/state";
import { defaultKeymap, indentWithTab } from "@codemirror/commands";
import { json } from "@codemirror/lang-json";
import { bracketMatching, foldGutter } from "@codemirror/language";
import { autocompletion } from "@codemirror/autocomplete";
import { portfolioJsonCompletionSource } from "@/codemirror/json-schema-complete";
import { editorBasics } from "@/codemirror/editorBasics";
import { focusTracker } from "@/codemirror/focusedEditor";
import { editorActionsKeymap } from "@/codemirror/runKeymap";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";
import type { SessionDiagnostic } from "@/types/session";

interface Props {
  value: string;
  onChange: (text: string) => void;
  diagnostics?: SessionDiagnostic[];
  onRun?: () => void;
  onOpenPalette?: () => void;
  runKeys?: string;
  paletteKeys?: string;
  /** Show a past version: no edits (set at mount). */
  readOnly?: boolean;
}

export default function RawJsonEditor({
  value,
  onChange,
  diagnostics = [],
  onRun,
  onOpenPalette,
  runKeys,
  paletteKeys,
  readOnly = false,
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
        bracketMatching(),
        json(),
        autocompletion({ override: [portfolioJsonCompletionSource] }),
        focusTracker(),
        themeCompartment.of(editorTheme(theme)),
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
    return () => { view.destroy(); viewRef.current = null; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    if (value === lastDispatchedRef.current) return;
    const current = view.state.doc.toString();
    if (value !== current) {
      view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: value } });
    }
    lastDispatchedRef.current = value;
  }, [value]);

  useEffect(() => {
    viewRef.current?.dispatch({ effects: actionsCompartment.reconfigure(buildActions()) });
  }, [runKeys, paletteKeys]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    viewRef.current?.dispatch({ effects: themeCompartment.reconfigure(editorTheme(theme)) });
  }, [theme]); // eslint-disable-line react-hooks/exhaustive-deps

  const errors = diagnostics.filter((d) => d.level === "error");
  const warnings = diagnostics.filter((d) => d.level === "warning");

  return (
    <div className="h-full flex flex-col">
      <div ref={containerRef} data-testid="json-editor" className="flex-1 overflow-hidden" />
      {(errors.length > 0 || warnings.length > 0) && (
        <div className="border-t border-slate-700 max-h-24 overflow-y-auto">
          {errors.map((d, i) => (
            <div key={`e-${i}`} className="px-2 py-0.5 text-mini text-red-400 bg-red-900/20">{d.message}</div>
          ))}
          {warnings.map((d, i) => (
            <div key={`w-${i}`} className="px-2 py-0.5 text-mini text-amber-400 bg-amber-900/20">{d.message}</div>
          ))}
        </div>
      )}
    </div>
  );
}
