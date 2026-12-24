import { useState, useRef, useEffect, useCallback } from "react";
import { EditorView, keymap, placeholder as cmPlaceholder } from "@codemirror/view";
import { apiPost } from "@/api/client";
import { EditorState, Compartment } from "@codemirror/state";
import { defaultKeymap } from "@codemirror/commands";
import { photontestLang } from "@/codemirror/photontest-lang";
import { editorBasics } from "@/codemirror/editorBasics";
import { focusTracker } from "@/codemirror/focusedEditor";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";
import { useShortcutStore } from "@/stores/shortcutStore";
import { editorActionsKeymap, EDITOR_RUN_EVENT } from "@/codemirror/runKeymap";
import { linter, type Diagnostic } from "@codemirror/lint";

interface Props {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  optional?: boolean;
  multiline?: boolean;
}

export default function ExpressionField({
  label,
  value,
  onChange,
  placeholder = "",
  optional = false,
  multiline = false,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<EditorView | null>(null);
  const themeCompartment = useRef(new Compartment()).current;
  const actionsCompartment = useRef(new Compartment()).current;
  const theme = useThemeStore((s) => s.theme);
  const runKeys = useShortcutStore((s) => s.getKeys("run"));
  const paletteKeys = useShortcutStore((s) => s.getKeys("palette"));
  // B8: guided fields run the session like the source editor does. The field
  // does not know its session, so it raises a bubbling DOM event that the
  // enclosing SessionTab handles.
  const buildActions = () =>
    editorActionsKeymap([
      { combo: runKeys, run: () => viewRef.current?.dom.dispatchEvent(new CustomEvent(EDITOR_RUN_EVENT, { bubbles: true })) },
      { combo: paletteKeys, run: () => window.dispatchEvent(new CustomEvent("photondesk:open-palette")) },
    ]);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;

  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [validationWarnings, setValidationWarnings] = useState<string[]>([]);
  const validateRef = useRef<() => void>(() => {});
  const diagnosticsRef = useRef<Diagnostic[]>([]);
  // L10: live (debounced) validation while typing — not just on blur.
  const validateTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const validate = useCallback(async () => {
    const expr = viewRef.current?.state.doc.toString().trim();
    if (!expr) {
      setValidationErrors([]);
      setValidationWarnings([]);
      return;
    }
    try {
      const result = await apiPost<{
        valid: boolean;
        errors: { message: string; suggestion?: string; start?: number; end?: number; severity?: string }[];
        warnings: { message: string; suggestion?: string; start?: number; end?: number; severity?: string }[];
      }>(
        "/expressions/validate",
        { expression: expr }
      );
      setValidationErrors(result.errors.map((e) =>
        e.suggestion ? `${e.message} (${e.suggestion})` : e.message
      ));
      setValidationWarnings(result.warnings.map((w) =>
        w.suggestion ? `${w.message} (${w.suggestion})` : w.message
      ));

      // Push diagnostics to CodeMirror
      const view = viewRef.current;
      if (view) {
        const diagnostics: Diagnostic[] = [];
        const docLen = view.state.doc.length;
        for (const e of result.errors) {
          diagnostics.push({
            from: e.start ?? 0,
            to: e.end ?? docLen,
            severity: "error",
            message: e.suggestion ? `${e.message} (${e.suggestion})` : e.message,
          });
        }
        for (const w of result.warnings) {
          diagnostics.push({
            from: w.start ?? 0,
            to: w.end ?? docLen,
            severity: "warning",
            message: w.suggestion ? `${w.message} (${w.suggestion})` : w.message,
          });
        }
        diagnosticsRef.current = diagnostics;
        // Force lint refresh
        view.dispatch({});
      }
    } catch {
      // validation unavailable
    }
  }, []);

  validateRef.current = validate;

  // L10: debounce live validation so a burst of keystrokes collapses into one
  // call (250ms idle), matching the responsiveness of the rest of the editor
  // without hammering the validate endpoint on every character.
  const VALIDATE_DEBOUNCE_MS = 250;
  const scheduleValidate = useCallback(() => {
    if (validateTimerRef.current !== null) clearTimeout(validateTimerRef.current);
    validateTimerRef.current = setTimeout(() => {
      validateTimerRef.current = null;
      validateRef.current();
    }, VALIDATE_DEBOUNCE_MS);
  }, []);
  const scheduleValidateRef = useRef(scheduleValidate);
  scheduleValidateRef.current = scheduleValidate;

  useEffect(() => {
    if (!containerRef.current) return;

    const state = EditorState.create({
      doc: value,
      extensions: [
        // A search panel is inappropriate for a single-line field and can disrupt its blur semantics.
        editorBasics({ search: multiline, label: "Rule" }),
        actionsCompartment.of(buildActions()),
        keymap.of(defaultKeymap),
        themeCompartment.of(editorTheme(theme)),
        photontestLang(),
        focusTracker(),
        linter(() => diagnosticsRef.current, { delay: 0 }),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            onChangeRef.current(update.state.doc.toString());
            // L10: validate live (debounced) as the user types, not only on blur.
            scheduleValidateRef.current();
          }
        }),
        EditorView.domEventHandlers({
          // Blur validates immediately (flush any pending debounce).
          blur: () => {
            if (validateTimerRef.current !== null) {
              clearTimeout(validateTimerRef.current);
              validateTimerRef.current = null;
            }
            validateRef.current();
            return false;
          },
        }),
        EditorView.theme({
          "&": {
            fontSize: "11px",
            maxHeight: multiline ? "120px" : "26px",
          },
          ".cm-content": {
            padding: "2px 4px",
            fontFamily: "monospace",
          },
          ".cm-focused": {
            outline: "1px solid #6366f1",
          },
          ".cm-scroller": {
            overflow: multiline ? "auto" : "hidden",
          },
        }),
        ...(placeholder ? [cmPlaceholder(placeholder)] : []),
        ...(multiline ? [] : [EditorState.transactionFilter.of((tr) => {
          if (tr.newDoc.lines > 1) return [];
          return tr;
        })]),
      ],
    });

    const view = new EditorView({ state, parent: containerRef.current });
    view.contentDOM?.setAttribute("aria-label", label);
    viewRef.current = view;

    return () => {
      if (validateTimerRef.current !== null) {
        clearTimeout(validateTimerRef.current);
        validateTimerRef.current = null;
      }
      view.destroy();
      viewRef.current = null;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Sync external value changes
  useEffect(() => {
    const view = viewRef.current;
    if (view && view.state.doc.toString() !== value) {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: value },
      });
    }
  }, [value]);

  // Re-color the editor when the app theme changes (N10).
  useEffect(() => {
    viewRef.current?.dispatch({ effects: themeCompartment.reconfigure(editorTheme(theme)) });
  }, [theme]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    viewRef.current?.dispatch({ effects: actionsCompartment.reconfigure(buildActions()) });
  }, [runKeys, paletteKeys]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex items-center gap-1">
        <label className="text-mini text-slate-500 font-medium">{label}</label>
        {optional && (
          <span className="text-micro text-slate-500 italic">optional</span>
        )}
      </div>
      <div
        ref={containerRef}
        data-testid="cm-container"
        className={`rounded border overflow-hidden ${
          validationErrors.length > 0
            ? "border-red-500 bg-slate-800"
            : validationWarnings.length > 0
            ? "border-amber-500 bg-slate-800"
            : "border-slate-700 bg-slate-800"
        }`}
      />
      {validationErrors.length > 0 && (
        <div className="text-micro text-red-400 mt-0.5">
          {validationErrors.map((e, i) => <div key={i}>{e}</div>)}
        </div>
      )}
      {validationWarnings.length > 0 && validationErrors.length === 0 && (
        <div className="text-micro text-amber-400 mt-0.5">
          {validationWarnings.map((w, i) => <div key={i}>{w}</div>)}
        </div>
      )}
    </div>
  );
}
