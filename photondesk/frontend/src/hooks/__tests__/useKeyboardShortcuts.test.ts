import { describe, it, expect, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import { useKeyboardShortcuts } from "../useKeyboardShortcuts";

function fireKey(key: string, opts: Partial<KeyboardEventInit> = {}) {
  window.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, ...opts }));
}

describe("useKeyboardShortcuts", () => {
  it("calls handler for matching shortcut", () => {
    const handler = vi.fn();
    renderHook(() => useKeyboardShortcuts({ "alt+1": handler }));
    fireKey("1", { altKey: true });
    expect(handler).toHaveBeenCalledOnce();
  });

  it("does not call handler for non-matching shortcut", () => {
    const handler = vi.fn();
    renderHook(() => useKeyboardShortcuts({ "alt+1": handler }));
    fireKey("2", { altKey: true });
    expect(handler).not.toHaveBeenCalled();
  });

  it("supports ctrl modifier", () => {
    const handler = vi.fn();
    renderHook(() => useKeyboardShortcuts({ "ctrl+k": handler }));
    fireKey("k", { ctrlKey: true });
    expect(handler).toHaveBeenCalledOnce();
  });

  it("ignores shortcuts when typing in input", () => {
    const handler = vi.fn();
    renderHook(() => useKeyboardShortcuts({ "alt+1": handler }));

    const input = document.createElement("input");
    document.body.appendChild(input);
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "1", altKey: true, bubbles: true }));
    document.body.removeChild(input);

    expect(handler).not.toHaveBeenCalled();
  });

  it("cleans up listener on unmount", () => {
    const handler = vi.fn();
    const { unmount } = renderHook(() => useKeyboardShortcuts({ "alt+1": handler }));
    unmount();
    fireKey("1", { altKey: true });
    expect(handler).not.toHaveBeenCalled();
  });
});
