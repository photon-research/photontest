import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import EditableTitle from "../EditableTitle";

describe("EditableTitle", () => {
  it("displays value as text", () => {
    render(<EditableTitle value="My Session" onSave={vi.fn()} />);
    expect(screen.getByText("My Session")).toBeTruthy();
  });

  it("shows placeholder when value is empty", () => {
    render(<EditableTitle value="" onSave={vi.fn()} placeholder="Untitled" />);
    expect(screen.getByText("Untitled")).toBeTruthy();
  });

  it("enters edit mode on click", () => {
    render(<EditableTitle value="My Session" onSave={vi.fn()} />);
    fireEvent.click(screen.getByText("My Session"));
    expect(screen.getByDisplayValue("My Session")).toBeTruthy();
  });

  it("calls onSave and exits edit mode on Enter", () => {
    const onSave = vi.fn();
    render(<EditableTitle value="Old" onSave={onSave} />);
    fireEvent.click(screen.getByText("Old"));
    const input = screen.getByDisplayValue("Old");
    fireEvent.change(input, { target: { value: "New Name" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSave).toHaveBeenCalledWith("New Name");
  });

  it("calls onSave on blur", () => {
    const onSave = vi.fn();
    render(<EditableTitle value="Test" onSave={onSave} />);
    fireEvent.click(screen.getByText("Test"));
    const input = screen.getByDisplayValue("Test");
    fireEvent.change(input, { target: { value: "Updated" } });
    fireEvent.blur(input);
    expect(onSave).toHaveBeenCalledWith("Updated");
  });

  it("reverts on Escape without calling onSave", () => {
    const onSave = vi.fn();
    render(<EditableTitle value="Original" onSave={onSave} />);
    fireEvent.click(screen.getByText("Original"));
    const input = screen.getByDisplayValue("Original");
    fireEvent.change(input, { target: { value: "Changed" } });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(onSave).not.toHaveBeenCalled();
    expect(screen.getByText("Original")).toBeTruthy();
  });
});
