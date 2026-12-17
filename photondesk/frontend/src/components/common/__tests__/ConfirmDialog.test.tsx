import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import ConfirmDialog from "../ConfirmDialog";

describe("ConfirmDialog", () => {
  const props = {
    open: true,
    title: "Delete?",
    message: "This cannot be undone.",
    confirmLabel: "Delete",
    onConfirm: vi.fn(),
    onCancel: vi.fn(),
  };

  it("renders when open", () => {
    render(<ConfirmDialog {...props} />);
    expect(screen.getByText("Delete?")).toBeTruthy();
    expect(screen.getByText("This cannot be undone.")).toBeTruthy();
    const dialog = screen.getByRole("dialog", { name: "Delete?" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(dialog.getAttribute("aria-describedby")).toBeTruthy();
  });

  it("does not render when closed", () => {
    const { container } = render(<ConfirmDialog {...props} open={false} />);
    expect(container.innerHTML).toBe("");
  });

  it("calls onConfirm when confirm button clicked", () => {
    const onConfirm = vi.fn();
    render(<ConfirmDialog {...props} onConfirm={onConfirm} />);
    fireEvent.click(screen.getByText("Delete"));
    expect(onConfirm).toHaveBeenCalled();
  });

  it("calls onCancel when cancel button clicked", () => {
    const onCancel = vi.fn();
    render(<ConfirmDialog {...props} onCancel={onCancel} />);
    fireEvent.click(screen.getByText("Cancel"));
    expect(onCancel).toHaveBeenCalled();
  });

  it("shows danger styling when danger prop is true", () => {
    render(<ConfirmDialog {...props} danger />);
    const btn = screen.getByText("Delete");
    expect(btn.className).toContain("bg-red");
  });
});
