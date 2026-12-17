import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook } from "@testing-library/react";
import { useChordShortcuts } from "../useChordShortcuts";

function fireKey(key: string, opts: Partial<KeyboardEventInit> = {}, target?: EventTarget) {
  const ev = new KeyboardEvent("keydown", { key, bubbles: true, ...opts });
  (target ?? window).dispatchEvent(ev);
}

describe("useChordShortcuts", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.runOnlyPendingTimers();
    vi.useRealTimers();
  });

  it("invokes the chord action when leader then key are pressed", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    fireKey("g");
    expect(action).not.toHaveBeenCalled();
    fireKey("r");
    expect(action).toHaveBeenCalledOnce();
  });

  it("does not invoke the action without the leader first", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });

  it("resets after a non-matching follow key (no action fires)", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    fireKey("g");
    fireKey("x"); // not a chord -> resets the pending leader
    expect(action).not.toHaveBeenCalled();
    // a subsequent valid follow key must NOT fire because the sequence reset
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });

  it("times out the leader after the configured window", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action }, timeoutMs: 1000 }));
    fireKey("g");
    vi.advanceTimersByTime(1001);
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });

  it("ignores leader/chord keys while typing in an input", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    const input = document.createElement("input");
    document.body.appendChild(input);
    fireKey("g", {}, input);
    fireKey("r", {}, input);
    document.body.removeChild(input);
    expect(action).not.toHaveBeenCalled();
  });

  it("does not start a sequence when leader pressed with a modifier", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    fireKey("g", { ctrlKey: true }); // ctrl+g is a real shortcut, not the leader
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });

  it("matches chord keys case-insensitively", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    fireKey("G");
    fireKey("R");
    expect(action).toHaveBeenCalledOnce();
  });

  it("supports multiple distinct chords under one leader", () => {
    const r = vi.fn();
    const d = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r, d } }));
    fireKey("g");
    fireKey("d");
    expect(d).toHaveBeenCalledOnce();
    expect(r).not.toHaveBeenCalled();
    fireKey("g");
    fireKey("r");
    expect(r).toHaveBeenCalledOnce();
  });

  it("can be disabled, in which case no chord fires", () => {
    const action = vi.fn();
    renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action }, enabled: false }));
    fireKey("g");
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });

  it("cleans up the listener on unmount", () => {
    const action = vi.fn();
    const { unmount } = renderHook(() => useChordShortcuts({ leader: "g", chords: { r: action } }));
    unmount();
    fireKey("g");
    fireKey("r");
    expect(action).not.toHaveBeenCalled();
  });
});
