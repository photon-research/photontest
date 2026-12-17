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

const light = tokensFor("light");

// Light editor chrome — backgrounds, gutters, selection, cursor — sourced from
// the shared light tokens so it matches the rest of the light UI.
const lightTheme = EditorView.theme(
  {
    "&": {
      color: light.text,
      backgroundColor: light.surface,
    },
    ".cm-content": {
      caretColor: light.accent,
    },
    ".cm-placeholder": {
      color: "#4b5563",
      opacity: "1",
    },
    ".cm-cursor, .cm-dropCursor": {
      borderLeftColor: light.accent,
    },
    "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection":
      {
        backgroundColor: "rgba(79,70,229,0.18)",
      },
    ".cm-activeLine": {
      backgroundColor: "rgba(79,70,229,0.06)",
    },
    ".cm-gutters": {
      backgroundColor: light.surfaceAlt,
      color: light.textMuted,
      border: "none",
    },
    ".cm-activeLineGutter": {
      backgroundColor: "rgba(79,70,229,0.10)",
    },
    ".cm-foldPlaceholder": {
      backgroundColor: light.surfaceAlt,
      color: light.textMuted,
      border: "none",
    },
  },
  { dark: false },
);

// Syntax colors for light mode. Kept deliberately small and high-contrast on
// white (WCAG-AA legible): keywords/operators, strings, numbers, comments.
const lightHighlightStyle = HighlightStyle.define([
  { tag: [t.keyword, t.operatorKeyword, t.modifier], color: "#7c3aed" },
  { tag: [t.propertyName, t.attributeName], color: "#0369a1" },
  { tag: [t.string, t.special(t.string)], color: "#15803d" },
  { tag: [t.number, t.bool, t.null], color: "#b45309" },
  { tag: [t.function(t.variableName), t.labelName], color: "#1d4ed8" },
  { tag: [t.comment, t.lineComment, t.blockComment], color: light.textMuted, fontStyle: "italic" },
  { tag: [t.bracket, t.punctuation, t.separator], color: light.text },
  { tag: t.invalid, color: light.negative },
]);

const LIGHT = [lightTheme, syntaxHighlighting(lightHighlightStyle)];

/**
 * Editor theme extension for the given app theme. `dark` reuses `oneDark`;
 * `light` is the token-driven light theme above. Stable references per theme so
 * `Compartment.reconfigure` only fires real work on an actual theme change.
 */
export function editorTheme(theme: Theme) {
  return theme === "light" ? LIGHT : oneDark;
}
