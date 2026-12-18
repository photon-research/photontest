// Single source of truth for the CodeMirror editor color theme in BOTH app
// themes. All three editors (PtsSourceEditor, RawJsonEditor, ExpressionField)
// drive a dedicated THEME Compartment off this so switching the app theme
// (`useThemeStore`) actually re-colors the editor surface instead of leaving a
// dark editor stranded on a white page (round-2 bug #5).
//
// DARK reuses the existing `oneDark` extension verbatim, so dark mode is
// visually unchanged. LIGHT is a small theme built from the shared semantic
// tokens (`@/constants/tokens`) plus a light syntax HighlightStyle, tuned for
// readable contrast on a white surface.

import { EditorView } from "@codemirror/view";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { tags as t } from "@lezer/highlight";
import { oneDark } from "@codemirror/theme-one-dark";
import { tokensFor, type Theme } from "@/constants/tokens";

// A light editor — backgrounds, gutters, selection, cursor and syntax colors — built from a theme's tokens, so the
// light and paper editors match the rest of their UI. `tint` is the "r,g,b" of the selection and active-line wash.
function lightEditor(tok: ReturnType<typeof tokensFor>, tint: string) {
  const chrome = EditorView.theme(
    {
      "&": { color: tok.text, backgroundColor: tok.surface },
      ".cm-content": { caretColor: tok.accent },
      ".cm-placeholder": { color: "#4b5563", opacity: "1" },
      ".cm-cursor, .cm-dropCursor": { borderLeftColor: tok.accent },
      "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection": {
        backgroundColor: `rgba(${tint},0.18)`,
      },
      ".cm-activeLine": { backgroundColor: `rgba(${tint},0.06)` },
      ".cm-gutters": { backgroundColor: tok.surfaceAlt, color: tok.textMuted, border: "none" },
      ".cm-activeLineGutter": { backgroundColor: `rgba(${tint},0.10)` },
      ".cm-foldPlaceholder": { backgroundColor: tok.surfaceAlt, color: tok.textMuted, border: "none" },
    },
    { dark: false },
  );
  // Syntax colors kept deliberately small and high-contrast on a light surface (WCAG-AA legible).
  const highlight = HighlightStyle.define([
    { tag: [t.keyword, t.operatorKeyword, t.modifier], color: "#7c3aed" },
    { tag: [t.propertyName, t.attributeName], color: "#0369a1" },
    { tag: [t.string, t.special(t.string)], color: "#15803d" },
    { tag: [t.number, t.bool, t.null], color: "#b45309" },
    { tag: [t.function(t.variableName), t.labelName], color: "#1d4ed8" },
    { tag: [t.comment, t.lineComment, t.blockComment], color: tok.textMuted, fontStyle: "italic" },
    { tag: [t.bracket, t.punctuation, t.separator], color: tok.text },
    { tag: t.invalid, color: tok.negative },
  ]);
  return [chrome, syntaxHighlighting(highlight)];
}

const LIGHT = lightEditor(tokensFor("light"), "79,70,229");
const PAPER = lightEditor(tokensFor("paper"), "179,54,31");

/**
 * Editor theme extension for the given app theme. `dark` reuses `oneDark`;
 * `light` and `paper` are the token-driven light editors above. Stable references per theme so
 * `Compartment.reconfigure` only fires real work on an actual theme change.
 */
export function editorTheme(theme: Theme) {
  return theme === "light" ? LIGHT : theme === "paper" ? PAPER : oneDark;
}
