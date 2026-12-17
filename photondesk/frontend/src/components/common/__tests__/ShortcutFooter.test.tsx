// frontend/src/components/common/__tests__/ShortcutFooter.test.tsx
//
// X2: persistent shortcut footer. A slim always-visible status bar surfacing
// the most useful keybindings (live from shortcutStore, so it reflects
// rebinds) plus discoverable entry points for Getting Started and the full
// keyboard cheatsheet.

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";
import ShortcutFooter from "../ShortcutFooter";
import { useShortcutStore } from "@/stores/shortcutStore";

const checkHealth = vi.fn();
vi.mock("@/api/client", () => ({ checkHealth: () => checkHealth() }));

beforeEach(() => {
  useShortcutStore.getState().resetAll();
  checkHealth.mockReset();
  checkHealth.mockResolvedValue({ status: "ok", version: "0.10.0" });
});

describe("ShortcutFooter (X2)", () => {
  it("renders live hints for core bindings", () => {
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    // Command palette default is ctrl+k → "Ctrl+K".
    expect(screen.getByText("Ctrl+K")).toBeTruthy();
    // Run backtest default is ctrl+shift+enter → "Ctrl+Shift+Enter".
    expect(screen.getByText("Ctrl+Shift+Enter")).toBeTruthy();
    expect(screen.queryByText("Agent")).toBeNull();
  });

  it("shows the agent hint only for an explicit internal build", () => {
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} showAgent />);
    expect(screen.getByText("Agent")).toBeTruthy();
    expect(screen.getByText("Ctrl+J")).toBeTruthy();
  });

  it("reflects a rebound key without remounting", () => {
    useShortcutStore.getState().updateBinding("palette", "ctrl+shift+p");
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(screen.getByText("Ctrl+Shift+P")).toBeTruthy();
    expect(screen.queryByText("Ctrl+K")).toBeNull();
  });

  it("surfaces the leader-chord discoverability hint (L7)", () => {
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(screen.getByText("Go to")).toBeTruthy();
    expect(screen.getByText("G …")).toBeTruthy();
  });

  it("invokes the Getting Started handler", () => {
    const onOpenGettingStarted = vi.fn();
    render(<ShortcutFooter onOpenGettingStarted={onOpenGettingStarted} onOpenShortcuts={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /getting started/i }));
    expect(onOpenGettingStarted).toHaveBeenCalledTimes(1);
  });

  it("invokes the keyboard-shortcuts handler", () => {
    const onOpenShortcuts = vi.fn();
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={onOpenShortcuts} />);
    fireEvent.click(screen.getByRole("button", { name: /shortcuts/i }));
    expect(onOpenShortcuts).toHaveBeenCalledTimes(1);
  });

  it("shows the backend version (B18)", async () => {
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(await screen.findByText("v0.10.0")).toBeTruthy();
  });

  it("says the engine is being prepared while the startup warm-up runs", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "0.10.0", engine_warmup: { state: "running", seconds: null, detail: null } });
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(await screen.findByText("Preparing the engine…")).toBeTruthy();
  });

  it("shows nothing about the engine once the warm-up is done", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "0.10.0", engine_warmup: { state: "done", seconds: 12, detail: null } });
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(await screen.findByText("v0.10.0")).toBeTruthy();
    expect(screen.queryByText("Preparing the engine…")).toBeNull();
  });

  it("keeps checking after a failed call, more slowly, so the label never freezes", async () => {
    vi.useFakeTimers();
    try {
      checkHealth
        .mockRejectedValueOnce(new Error("backend restarting"))
        .mockResolvedValue({ status: "ok", version: "0.10.0", engine_warmup: { state: "done", seconds: 1, detail: null } });
      render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
      await act(async () => { await Promise.resolve(); });
      expect(checkHealth).toHaveBeenCalledTimes(1);
      await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
      expect(checkHealth).toHaveBeenCalledTimes(1); // slower than the warm-up pace
      await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
      expect(checkHealth).toHaveBeenCalledTimes(2);
      expect(screen.getByText("v0.10.0")).toBeTruthy();
      await act(async () => { await vi.advanceTimersByTimeAsync(60000); });
      expect(checkHealth).toHaveBeenCalledTimes(2); // answered and not warming up: done
    } finally {
      vi.useRealTimers();
    }
  });

  it("says nothing while a background warm-up (Rust core installed) runs", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "0.10.0", engine_warmup: { state: "running", seconds: null, detail: null, background: true } });
    render(<ShortcutFooter onOpenGettingStarted={vi.fn()} onOpenShortcuts={vi.fn()} />);
    expect(await screen.findByText("v0.10.0")).toBeTruthy();
    expect(screen.queryByText("Preparing the engine…")).toBeNull();
  });
});
