import { describe, it, expect, vi, beforeEach } from "vitest";
import { render } from "@testing-library/react";
import PtsSourceEditor from "../PtsSourceEditor";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";

// N10: the PTS source editor must select its CodeMirror theme from the shared
// editorTheme helper, driven by the theme store, via a dedicated THEME
// Compartment (separate from the existing actions Compartment).
vi.mock("@codemirror/view", () => {
  class MockEditorView {
    state = { doc: { toString: () => "", length: 0 } };
    destroy = vi.fn();
    dispatch = vi.fn();
    constructor(opts: any) {
      if (opts?.parent) opts.parent.textContent = "CodeMirror editor";
    }
    static updateListener = { of: vi.fn().mockReturnValue([]) };
    static theme = vi.fn().mockReturnValue([]);
    static domEventHandlers = vi.fn().mockReturnValue([]);
  }
  return {
    EditorView: MockEditorView,
    keymap: { of: vi.fn().mockReturnValue([]) },
    lineNumbers: vi.fn().mockReturnValue([]),
    ViewPlugin: { define: vi.fn().mockReturnValue([]) },
  };
});
vi.mock("@codemirror/state", () => {
  class MockCompartment {
    of = vi.fn().mockReturnValue([]);
    reconfigure = vi.fn().mockReturnValue([]);
  }
  return {
    EditorState: { create: vi.fn().mockReturnValue({}) },
    Compartment: MockCompartment,
    Prec: { highest: vi.fn((x) => x) },
  };
});
vi.mock("@codemirror/commands", () => ({ defaultKeymap: [], indentWithTab: {} }));
vi.mock("@/codemirror/editorBasics", () => ({
  editorBasics: vi.fn().mockReturnValue([]),
}));
vi.mock("@codemirror/language", () => ({ foldGutter: vi.fn().mockReturnValue([]) }));
vi.mock("@/codemirror/photontest-pts-lang", () => ({
  photontestPtsLang: vi.fn().mockReturnValue([]),
}));
vi.mock("@/codemirror/editorTheme", () => ({
  editorTheme: vi.fn((theme: string) => `theme:${theme}`),
}));

describe("PtsSourceEditor theme", () => {
  beforeEach(() => {
    vi.mocked(editorTheme).mockClear();
    useThemeStore.setState({ theme: "dark" });
  });

  it("drives the editor theme off the theme store (light)", () => {
    useThemeStore.setState({ theme: "light" });
    render(<PtsSourceEditor value="" onChange={vi.fn()} diagnostics={[]} />);
    expect(editorTheme).toHaveBeenCalledWith("light");
  });

  it("uses the dark editor theme when theme=dark", () => {
    useThemeStore.setState({ theme: "dark" });
    render(<PtsSourceEditor value="" onChange={vi.fn()} diagnostics={[]} />);
    expect(editorTheme).toHaveBeenCalledWith("dark");
  });
});
