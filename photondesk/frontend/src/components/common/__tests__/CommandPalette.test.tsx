import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import CommandPalette from "../CommandPalette";
import type { Command } from "@/hooks/useCommandRegistry";

const mockCommands: Command[] = [
  { id: "new-session", label: "New Session", action: vi.fn(), shortcut: "Ctrl+N" },
  { id: "open-data", label: "Open Data Explorer", action: vi.fn() },
  { id: "toggle-agent", label: "Toggle Agent Panel", action: vi.fn(), shortcut: "Ctrl+J" },
];

describe("CommandPalette", () => {
  it("renders when open", () => {
    render(<CommandPalette open={true} onClose={vi.fn()} commands={mockCommands} />);
    expect(screen.getByPlaceholderText(/type a command/i)).toBeTruthy();
  });

  it("does not render when closed", () => {
    render(<CommandPalette open={false} onClose={vi.fn()} commands={mockCommands} />);
    expect(screen.queryByPlaceholderText(/type a command/i)).toBeNull();
  });

  it("shows all commands initially", () => {
    render(<CommandPalette open={true} onClose={vi.fn()} commands={mockCommands} />);
    expect(screen.getByText("New Session")).toBeTruthy();
    expect(screen.getByText("Open Data Explorer")).toBeTruthy();
    expect(screen.getByText("Toggle Agent Panel")).toBeTruthy();
  });

  it("filters commands on input", () => {
    render(<CommandPalette open={true} onClose={vi.fn()} commands={mockCommands} />);
    fireEvent.change(screen.getByPlaceholderText(/type a command/i), {
      target: { value: "session" },
    });
    expect(screen.getByText("New Session")).toBeTruthy();
    expect(screen.queryByText("Toggle Agent Panel")).toBeNull();
  });

  it("calls action and closes on click", () => {
    const onClose = vi.fn();
    const cmds = mockCommands.map((c) => ({ ...c, action: vi.fn() }));
    render(<CommandPalette open={true} onClose={onClose} commands={cmds} />);
    fireEvent.click(screen.getByText("New Session"));
    expect(cmds[0].action).toHaveBeenCalled();
    expect(onClose).toHaveBeenCalled();
  });

  it("closes on Escape key", () => {
    const onClose = vi.fn();
    render(<CommandPalette open={true} onClose={onClose} commands={mockCommands} />);
    fireEvent.keyDown(screen.getByPlaceholderText(/type a command/i), { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });

  it("shows shortcut labels", () => {
    render(<CommandPalette open={true} onClose={vi.fn()} commands={mockCommands} />);
    expect(screen.getByText("Ctrl+N")).toBeTruthy();
  });

  it("fuzzy-matches non-contiguous queries", () => {
    render(<CommandPalette open={true} onClose={vi.fn()} commands={mockCommands} />);
    fireEvent.change(screen.getByPlaceholderText(/type a command/i), {
      target: { value: "opda" }, // subsequence of "Open Data Explorer"
    });
    expect(screen.getByText("Open Data Explorer")).toBeTruthy();
    expect(screen.queryByText("New Session")).toBeNull();
  });

  it("descends into a submenu instead of closing", () => {
    const onClose = vi.fn();
    const submenuAction = vi.fn();
    const commands: Command[] = [
      {
        id: "go-to-session",
        label: "Go to session…",
        action: vi.fn(),
        submenu: () => [
          { id: "goto-s1", label: "Alpha Session", action: submenuAction },
        ],
      },
    ];
    render(<CommandPalette open={true} onClose={onClose} commands={commands} />);

    fireEvent.click(screen.getByText("Go to session…"));
    // Did not close; instead the submenu item is shown.
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Alpha Session"));
    expect(submenuAction).toHaveBeenCalled();
    expect(onClose).toHaveBeenCalled();
  });
});
