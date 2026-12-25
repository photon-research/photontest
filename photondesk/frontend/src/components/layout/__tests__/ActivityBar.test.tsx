import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import ActivityBar from "../ActivityBar";

const defaultProps = {
  activeMode: "sessions" as const,
  onModeChange: vi.fn(),
  activeWorkspace: 0,
  onWorkspaceChange: vi.fn(),
  workspaceNames: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
  onRenameWorkspace: vi.fn(),
};

describe("ActivityBar", () => {
  it("renders three sidebar mode icons", () => {
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByTitle("Scripts")).toBeTruthy();
    expect(screen.getByTitle("Data")).toBeTruthy();
    expect(screen.getByTitle("Settings")).toBeTruthy();
  });

  it("renders visible text labels under the mode icons (X2: no hover-only icons)", () => {
    render(<ActivityBar {...defaultProps} />);
    // Labels are real on-screen text, not just title tooltips.
    expect(screen.getByText("Scripts")).toBeTruthy();
    expect(screen.getByText("Library")).toBeTruthy();
    expect(screen.getByText("Data")).toBeTruthy();
    expect(screen.getByText("Settings")).toBeTruthy();
    expect(screen.getByText("Compare")).toBeTruthy();
  });

  it("renders 4 workspace buttons", () => {
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByText("1")).toBeTruthy();
    expect(screen.getByText("2")).toBeTruthy();
    expect(screen.getByText("3")).toBeTruthy();
    expect(screen.getByText("4")).toBeTruthy();
  });

  it("calls onModeChange when icon clicked", () => {
    const onModeChange = vi.fn();
    render(<ActivityBar {...defaultProps} onModeChange={onModeChange} />);
    fireEvent.click(screen.getByTitle("Data"));
    expect(onModeChange).toHaveBeenCalledWith("data");
  });

  it("calls onWorkspaceChange when workspace button clicked", () => {
    const onWorkspaceChange = vi.fn();
    render(<ActivityBar {...defaultProps} onWorkspaceChange={onWorkspaceChange} />);
    fireEvent.click(screen.getByText("3"));
    expect(onWorkspaceChange).toHaveBeenCalledWith(2);
  });

  it("highlights active workspace", () => {
    render(<ActivityBar {...defaultProps} activeWorkspace={1} />);
    const btn2 = screen.getByText("2");
    expect(btn2.className).toContain("bg-indigo-500");
  });
});

describe("ActivityBar workspace rename", () => {
  it("shows workspace name as tooltip on workspace buttons", () => {
    render(
      <ActivityBar
        {...defaultProps}
        workspaceNames={["Alpha", "Beta", "Gamma", "Delta"]}
      />
    );
    const btn1 = screen.getByText("1");
    expect(btn1).toBeTruthy();
    expect(btn1.getAttribute("title") ?? "").toContain("Alpha");
  });

  it("double-click on workspace button shows popover rename input", () => {
    render(<ActivityBar {...defaultProps} />);
    fireEvent.doubleClick(screen.getByText("1"));
    expect(screen.getByRole("textbox")).toBeTruthy();
  });

  it("confirms rename on Enter key and calls onRenameWorkspace", () => {
    const onRename = vi.fn();
    render(<ActivityBar {...defaultProps} onRenameWorkspace={onRename} />);
    fireEvent.doubleClick(screen.getByText("1"));
    const input = screen.getByRole("textbox");
    fireEvent.change(input, { target: { value: "New Name" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onRename).toHaveBeenCalledWith(0, "New Name");
  });

  it("cancels rename on Escape key", () => {
    const onRename = vi.fn();
    render(<ActivityBar {...defaultProps} onRenameWorkspace={onRename} />);
    fireEvent.doubleClick(screen.getByText("1"));
    const input = screen.getByRole("textbox");
    fireEvent.keyDown(input, { key: "Escape" });
    expect(onRename).not.toHaveBeenCalled();
    // Input gone, button is back
    expect(screen.getByText("1")).toBeTruthy();
  });

  it("surfaces the rename affordance in the workspace button tooltip", () => {
    render(<ActivityBar {...defaultProps} />);
    // Tooltip should explain how to rename, not just show the name.
    const btn1 = screen.getByText("1");
    expect(btn1.getAttribute("title") ?? "").toMatch(/double-click to rename/i);
  });
});

describe("ActivityBar workspace explainer (X5)", () => {
  it("renders a visible Workspaces label above the workspace buttons", () => {
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByText(/workspaces/i)).toBeTruthy();
  });

  it("has a workspaces help/explainer button", () => {
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByLabelText("About workspaces")).toBeTruthy();
  });

  it("explainer is hidden until the help button is clicked", () => {
    render(<ActivityBar {...defaultProps} />);
    expect(screen.queryByRole("dialog", { name: /about workspaces/i })).toBeNull();
    fireEvent.click(screen.getByLabelText("About workspaces"));
    expect(screen.getByRole("dialog", { name: /about workspaces/i })).toBeTruthy();
  });

  it("explainer text describes what workspaces are and how to rename them", () => {
    render(<ActivityBar {...defaultProps} />);
    fireEvent.click(screen.getByLabelText("About workspaces"));
    const dialog = screen.getByRole("dialog", { name: /about workspaces/i });
    expect(dialog.textContent ?? "").toMatch(/independent layout/i);
    expect(dialog.textContent ?? "").toMatch(/double-click/i);
  });

  it("closes the explainer on Escape", () => {
    render(<ActivityBar {...defaultProps} />);
    fireEvent.click(screen.getByLabelText("About workspaces"));
    expect(screen.getByRole("dialog", { name: /about workspaces/i })).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: /about workspaces/i })).toBeNull();
  });

  it("marks Live instead of Scripts while the Live page is open", () => {
    const marked = (title: string) => screen.getByTitle(title).className.includes("bg-indigo-500");
    const { rerender } = render(<ActivityBar {...defaultProps} onOpenLive={vi.fn()} />);
    expect([marked("Scripts"), marked("Live Trading")]).toEqual([true, false]);
    rerender(<ActivityBar {...defaultProps} onOpenLive={vi.fn()} liveOpen />);
    expect([marked("Scripts"), marked("Live Trading")]).toEqual([false, true]);
  });
});
