import { describe, it, expect, vi } from "vitest";
import { render, screen, act } from "@testing-library/react";
import PtsSourceEditor from "../PtsSourceEditor";

// TEST APPROACH (real key path):
// The spec offered two approaches: (1) focus `.cm-content` and dispatch a real
// keydown so CodeMirror's keymap routes the bound action, or (2) a fallback
// that invokes the keymap binding directly if happy-dom does not route the
// synthetic key. We probed happy-dom and confirmed it DOES route the synthetic
// Ctrl+Shift+Enter through CodeMirror's view handler (onRun fires once), so we
// use approach (1) — the real key path — here. The binding wiring is also
// proven deterministically at the unit level in
// src/codemirror/__tests__/runKeymap.test.ts (binding.run() invoked directly),
// and end-to-end in e2e/run-from-editor.spec.ts (Playwright / real browser).

describe("PtsSourceEditor run keybinding", () => {
  it("invokes onRun when Ctrl+Shift+Enter is pressed inside the editor", () => {
    const onRun = vi.fn();
    render(
      <PtsSourceEditor
        value="Portfolio: Test"
        onChange={vi.fn()}
        diagnostics={[]}
        onRun={onRun}
        runKeys="ctrl+shift+enter"
      />,
    );

    const editor = screen.getByTestId("pts-source-editor");
    const content = editor.querySelector(".cm-content") as HTMLElement | null;
    expect(content).not.toBeNull();

    act(() => {
      content!.focus();
      content!.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          ctrlKey: true,
          shiftKey: true,
          bubbles: true,
        }),
      );
    });

    expect(onRun).toHaveBeenCalledTimes(1);
  });

  it("does not invoke onRun for a plain Enter keypress", () => {
    const onRun = vi.fn();
    render(
      <PtsSourceEditor
        value="Portfolio: Test"
        onChange={vi.fn()}
        diagnostics={[]}
        onRun={onRun}
        runKeys="ctrl+shift+enter"
      />,
    );

    const content = screen
      .getByTestId("pts-source-editor")
      .querySelector(".cm-content") as HTMLElement;

    act(() => {
      content.focus();
      content.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
      );
    });

    expect(onRun).not.toHaveBeenCalled();
  });
});
