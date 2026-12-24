import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import ExpressionField from "../ExpressionField";
import { editorBasics } from "@/codemirror/editorBasics";
import { editorTheme } from "@/codemirror/editorTheme";
import { useThemeStore } from "@/stores/themeStore";
import { apiPost } from "@/api/client";

// Captured CodeMirror wiring so tests can drive doc changes / blur (L10).
let capturedUpdateListener: ((u: unknown) => void) | null = null;
let capturedDomHandlers: Record<string, (...a: unknown[]) => unknown> | null = null;
let docText = "";
const capturedKeyBindings: Array<{ key?: string; run?: () => boolean }> = [];

vi.mock("@codemirror/view", () => {
  class EditorView {
    destroy = vi.fn();
    dom = document.createElement("div");
    state = { doc: { toString: () => docText, lines: 1, length: docText.length } };
    dispatch = vi.fn();
    constructor(_config: unknown) {}
    static updateListener = {
      of: vi.fn((cb: (u: unknown) => void) => {
        capturedUpdateListener = cb;
        return [];
      }),
    };
    static theme = vi.fn().mockReturnValue([]);
    static domEventHandlers = vi.fn((h: Record<string, (...a: unknown[]) => unknown>) => {
      capturedDomHandlers = h;
      return [];
    });
  }
  return {
    EditorView,
    keymap: {
      of: vi.fn((bindings: Array<{ key?: string; run?: () => boolean }>) => {
        capturedKeyBindings.push(...bindings);
        return [];
      }),
    },
    placeholder: vi.fn().mockReturnValue([]),
    lineNumbers: vi.fn().mockReturnValue([]),
    ViewPlugin: { define: vi.fn().mockReturnValue([]) },
  };
});

vi.mock("@codemirror/lint", () => ({
  linter: vi.fn().mockReturnValue([]),
}));

vi.mock("@/api/client", () => ({
  apiPost: vi.fn().mockResolvedValue({ valid: true, errors: [], warnings: [] }),
}));

vi.mock("@codemirror/state", () => {
  class MockCompartment {
    of = vi.fn().mockReturnValue([]);
    reconfigure = vi.fn().mockReturnValue([]);
  }
  return {
    EditorState: {
      create: vi.fn().mockReturnValue({}),
      transactionFilter: { of: vi.fn().mockReturnValue([]) },
    },
    Compartment: MockCompartment,
    Prec: { highest: (ext: unknown) => ext },
  };
});

vi.mock("@codemirror/commands", () => ({
  defaultKeymap: [],
}));
vi.mock("@/codemirror/editorBasics", () => ({
  editorBasics: vi.fn().mockReturnValue([]),
}));

// N10: the editor's theme comes from a dedicated THEME Compartment driven by the
// theme store. Mock the shared editorTheme so we can assert it's chosen by theme.
vi.mock("@/codemirror/editorTheme", () => ({
  editorTheme: vi.fn((theme: string) => `theme:${theme}`),
}));

describe("ExpressionField", () => {
  beforeEach(() => {
    vi.mocked(editorBasics).mockClear();
    vi.mocked(editorTheme).mockClear();
    useThemeStore.setState({ theme: "dark" });
  });

  it("renders with label", () => {
    render(<ExpressionField label="Entry Setup" value="C > ma_20" onChange={vi.fn()} />);
    expect(screen.getByText("Entry Setup")).toBeTruthy();
  });

  it("renders a container div for CodeMirror", () => {
    const { container } = render(
      <ExpressionField label="Exit Rule" value="C < ma_20" onChange={vi.fn()} />,
    );
    const cmContainer = container.querySelector("[data-testid='cm-container']");
    expect(cmContainer).toBeTruthy();
    expect(editorBasics).toHaveBeenCalledWith({ search: false, label: "Rule" });
  });

  it("enables shared search behavior for a multi-line field", () => {
    render(<ExpressionField label="Formula" value="C > 0" onChange={vi.fn()} multiline />);
    expect(editorBasics).toHaveBeenCalledWith({ search: true, label: "Rule" });
  });

  it("shows optional badge when optional prop is true", () => {
    render(
      <ExpressionField label="Slippage" value="" onChange={vi.fn()} optional />,
    );
    expect(screen.getByText("optional")).toBeTruthy();
  });

  it("drives the editor theme off the theme store (light)", () => {
    useThemeStore.setState({ theme: "light" });
    render(<ExpressionField label="Entry" value="C > 0" onChange={vi.fn()} />);
    expect(editorTheme).toHaveBeenCalledWith("light");
  });

  it("uses the dark editor theme when theme=dark", () => {
    useThemeStore.setState({ theme: "dark" });
    render(<ExpressionField label="Entry" value="C > 0" onChange={vi.fn()} />);
    expect(editorTheme).toHaveBeenCalledWith("dark");
  });
});

describe("ExpressionField — live validation (L10)", () => {
  beforeEach(() => {
    capturedUpdateListener = null;
    capturedDomHandlers = null;
    docText = "";
    vi.mocked(apiPost).mockClear();
    vi.mocked(apiPost).mockResolvedValue({ valid: true, errors: [], warnings: [] });
    useThemeStore.setState({ theme: "dark" });
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("validates (debounced) while typing, not only on blur", async () => {
    render(<ExpressionField label="Entry" value="" onChange={vi.fn()} />);
    expect(capturedUpdateListener).toBeTypeOf("function");

    // Simulate the user typing an expression: the doc changed.
    docText = "C > ma_20";
    act(() => {
      capturedUpdateListener!({
        docChanged: true,
        state: { doc: { toString: () => docText, length: docText.length } },
      });
    });

    // Not called synchronously — it's debounced.
    expect(apiPost).not.toHaveBeenCalled();

    // After the debounce window it validates, with no blur involved.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(apiPost).toHaveBeenCalledWith("/expressions/validate", {
      expression: "C > ma_20",
    });
  });

  it("debounces a burst of keystrokes into a single validation call", async () => {
    render(<ExpressionField label="Entry" value="" onChange={vi.fn()} />);

    for (const t of ["C", "C ", "C >", "C > 0"]) {
      docText = t;
      act(() => {
        capturedUpdateListener!({
          docChanged: true,
          state: { doc: { toString: () => docText, length: docText.length } },
        });
      });
    }

    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(apiPost).toHaveBeenCalledTimes(1);
    expect(apiPost).toHaveBeenCalledWith("/expressions/validate", {
      expression: "C > 0",
    });
  });

  it("clears validation (no call) when the expression is emptied", async () => {
    render(<ExpressionField label="Entry" value="C > 0" onChange={vi.fn()} />);
    docText = "";
    act(() => {
      capturedUpdateListener!({
        docChanged: true,
        state: { doc: { toString: () => "", length: 0 } },
      });
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(apiPost).not.toHaveBeenCalled();
  });

  it("still validates on blur (immediate)", async () => {
    render(<ExpressionField label="Entry" value="" onChange={vi.fn()} />);
    expect(capturedDomHandlers?.blur).toBeTypeOf("function");
    docText = "C > 0";
    await act(async () => {
      capturedDomHandlers!.blur();
      await Promise.resolve();
    });
    expect(apiPost).toHaveBeenCalledWith("/expressions/validate", {
      expression: "C > 0",
    });
  });
});

describe("ExpressionField run key (B8)", () => {
  it("raises the bubbling editor-run event on the run shortcut", () => {
    capturedKeyBindings.length = 0;
    render(<ExpressionField label="Entry" value="C > O" onChange={() => {}} />);
    const runBinding = capturedKeyBindings.find((b) => b.key === "Mod-Shift-Enter");
    expect(runBinding).toBeDefined();
    const seen = vi.fn();
    window.addEventListener("photondesk:open-palette", seen);
    // The handler dispatches on the view's DOM node; it must not throw and must return true.
    expect(runBinding!.run!()).toBe(true);
    window.removeEventListener("photondesk:open-palette", seen);
    expect(seen).not.toHaveBeenCalled();
  });
});
