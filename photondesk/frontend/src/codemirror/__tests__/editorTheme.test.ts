import { describe, it, expect } from "vitest";
import { oneDark } from "@codemirror/theme-one-dark";
import { editorTheme } from "../editorTheme";

// N10: each CodeMirror editor must pick a light theme extension at theme=light
// and oneDark at theme=dark, driven by a dedicated THEME Compartment. The actual
// theme object is owned here so all three editors (PTS source, raw JSON,
// ExpressionField) share a single source of truth.
describe("editorTheme", () => {
  it("returns the oneDark theme for dark", () => {
    expect(editorTheme("dark")).toBe(oneDark);
  });

  it("returns a defined, non-oneDark extension for light", () => {
    const light = editorTheme("light");
    expect(light).toBeDefined();
    expect(light).not.toBe(oneDark);
  });

  it("returns distinct extensions for the two themes", () => {
    expect(editorTheme("light")).not.toBe(editorTheme("dark"));
  });
});

describe("paper editor", () => {
  it("is its own stable light editor", () => {
    expect(editorTheme("paper")).toBe(editorTheme("paper"));
    expect(editorTheme("paper")).not.toBe(editorTheme("light"));
    expect(editorTheme("paper")).not.toBe(editorTheme("dark"));
  });
});
