// frontend/src/components/settings/__tests__/KeyCaptureDialog.test.tsx
import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import KeyCaptureDialog from "../KeyCaptureDialog";

describe("KeyCaptureDialog", () => {
  const defaultProps = {
    open: true,
    currentKeys: "ctrl+k",
    label: "Command Palette",
    onSave: vi.fn(),
    onCancel: vi.fn(),
    validateKeys: vi.fn().mockReturnValue(null),
  };

  it("renders when open", () => {
    render(<KeyCaptureDialog {...defaultProps} />);
    expect(screen.getByText(/Command Palette/)).toBeTruthy();
  });

  it("does not render when closed", () => {
    const { container } = render(<KeyCaptureDialog {...defaultProps} open={false} />);
    expect(container.innerHTML).toBe("");
  });

  it("captures key combination on keydown", () => {
    render(<KeyCaptureDialog {...defaultProps} />);
    fireEvent.keyDown(window, { key: "m", ctrlKey: true });
    expect(screen.getByText("Ctrl + M")).toBeTruthy();
  });

  it("shows error when validateKeys returns message", () => {
    const validate = vi.fn().mockReturnValue("Already in use by Agent");
    render(<KeyCaptureDialog {...defaultProps} validateKeys={validate} />);
    fireEvent.keyDown(window, { key: "j", ctrlKey: true });
    expect(screen.getByText("Already in use by Agent")).toBeTruthy();
  });

  it("calls onSave with captured keys", () => {
    const onSave = vi.fn();
    render(<KeyCaptureDialog {...defaultProps} onSave={onSave} />);
    fireEvent.keyDown(window, { key: "m", ctrlKey: true });
    fireEvent.click(screen.getByText("Save"));
    expect(onSave).toHaveBeenCalledWith("ctrl+m");
  });

  it("calls onCancel when Cancel clicked", () => {
    const onCancel = vi.fn();
    render(<KeyCaptureDialog {...defaultProps} onCancel={onCancel} />);
    fireEvent.click(screen.getByText("Cancel"));
    expect(onCancel).toHaveBeenCalled();
  });
});
