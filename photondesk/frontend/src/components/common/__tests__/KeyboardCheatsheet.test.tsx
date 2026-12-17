import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import KeyboardCheatsheet from "../KeyboardCheatsheet";
import { useShortcutStore } from "@/stores/shortcutStore";

beforeEach(() => {
  useShortcutStore.getState().resetAll();
});

describe("KeyboardCheatsheet", () => {
  it("does not render when closed", () => {
    render(<KeyboardCheatsheet open={false} onClose={vi.fn()} />);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("renders live bindings from the store grouped by category", () => {
    render(<KeyboardCheatsheet open={true} onClose={vi.fn()} />);
    // A Navigation binding
    expect(screen.getByText("Command Palette")).toBeTruthy();
    // An Actions binding
    expect(screen.getByText("Run Backtest")).toBeTruthy();
    // Category headers
    expect(screen.getByText("Navigation")).toBeTruthy();
    expect(screen.getByText("Actions")).toBeTruthy();
    // Tab nav bindings appear
    expect(screen.getByText("Next Tab")).toBeTruthy();
    expect(screen.queryByText("Toggle Agent Panel")).toBeNull();
  });

  it("shows the agent binding only for an explicit internal build", () => {
    render(<KeyboardCheatsheet open={true} onClose={vi.fn()} showAgent />);
    expect(screen.getByText("Toggle Agent Panel")).toBeTruthy();
  });

  it("shows the formatted live keys for a binding", () => {
    render(<KeyboardCheatsheet open={true} onClose={vi.fn()} />);
    expect(screen.getByText("Ctrl+K")).toBeTruthy();
    expect(screen.getByText("Ctrl+Shift+Enter")).toBeTruthy();
  });

  it("reflects a rebind in the displayed keys", () => {
    useShortcutStore.getState().updateBinding("palette", "ctrl+p");
    render(<KeyboardCheatsheet open={true} onClose={vi.fn()} />);
    expect(screen.getByText("Ctrl+P")).toBeTruthy();
    expect(screen.queryByText("Ctrl+K")).toBeNull();
  });

  it("lists the leader-key chord sequences (L7)", () => {
    render(<KeyboardCheatsheet open={true} onClose={vi.fn()} />);
    expect(screen.getByText(/Chords \(Leader: G\)/)).toBeTruthy();
    expect(screen.getByText("Jump to tab N")).toBeTruthy();
    expect(screen.getByText("G then 1–9")).toBeTruthy();
    expect(screen.getByText("Recent Runs")).toBeTruthy();
    expect(screen.getByText("G then R")).toBeTruthy();
    expect(screen.getByText("Data Explorer")).toBeTruthy();
    expect(screen.getByText("G then D")).toBeTruthy();
  });

  it("calls onClose on Escape", () => {
    const onClose = vi.fn();
    render(<KeyboardCheatsheet open={true} onClose={onClose} />);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });
});
