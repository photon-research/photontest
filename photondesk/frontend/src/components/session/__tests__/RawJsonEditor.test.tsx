import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";
import RawJsonEditor from "../RawJsonEditor";
import { editorBasics } from "@/codemirror/editorBasics";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";

vi.mock("@codemirror/view", () => {
  class MockEditorView {
    state = { doc: { toString: () => "", length: 0 } };
    destroy = vi.fn();
    dispatch = vi.fn();
    constructor(opts: any) {
      if (opts?.parent) {
        opts.parent.textContent = "CodeMirror editor";
      }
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
vi.mock("@codemirror/commands", () => ({
  defaultKeymap: [],
  indentWithTab: {},
}));
vi.mock("@/codemirror/editorBasics", () => ({
  editorBasics: vi.fn().mockReturnValue([]),
}));
vi.mock("@codemirror/lang-json", () => ({
  json: vi.fn().mockReturnValue([]),
}));
vi.mock("@codemirror/language", () => ({
  bracketMatching: vi.fn().mockReturnValue([]),
  foldGutter: vi.fn().mockReturnValue([]),
}));
// N10: editor theme comes from a dedicated THEME Compartment driven by the
// theme store; mock the shared editorTheme so we can assert it's chosen by theme.
vi.mock("@/codemirror/editorTheme", () => ({
  editorTheme: vi.fn((theme: string) => `theme:${theme}`),
}));

describe("RawJsonEditor", () => {
  beforeEach(() => {
    vi.mocked(editorTheme).mockClear();
    useThemeStore.setState({ theme: "dark" });
  });

  it("renders a CodeMirror container", () => {
    const { container } = render(
      <RawJsonEditor value='{"name":"Test"}' onChange={vi.fn()} />,
    );
    const cm = container.querySelector("[data-testid='json-editor']");
    expect(cm).toBeTruthy();
    expect(editorBasics).toHaveBeenCalledWith();
  });

  it("renders error diagnostics when present", () => {
    render(
      <RawJsonEditor
        value='{"name":"Test"}'
        onChange={vi.fn()}
        diagnostics={[{ level: "error", message: "Invalid JSON at line 5" }]}
      />,
    );
    expect(screen.getByText("Invalid JSON at line 5")).toBeTruthy();
  });

  it("renders warning diagnostics when present", () => {
    render(
      <RawJsonEditor
        value='{"name":"Test"}'
        onChange={vi.fn()}
        diagnostics={[{ level: "warning", message: "Missing optional field" }]}
      />,
    );
    expect(screen.getByText("Missing optional field")).toBeTruthy();
  });

  it("drives the editor theme off the theme store (light)", () => {
    useThemeStore.setState({ theme: "light" });
    render(<RawJsonEditor value='{"name":"Test"}' onChange={vi.fn()} />);
    expect(editorTheme).toHaveBeenCalledWith("light");
  });

  it("uses the dark editor theme when theme=dark", () => {
    useThemeStore.setState({ theme: "dark" });
    render(<RawJsonEditor value='{"name":"Test"}' onChange={vi.fn()} />);
    expect(editorTheme).toHaveBeenCalledWith("dark");
  });
});
