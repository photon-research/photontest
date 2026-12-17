import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import ContextMenu from "../ContextMenu";

describe("ContextMenu", () => {
  it("renders menu items", () => {
    render(
      <ContextMenu
        x={100}
        y={100}
        items={[
          { label: "Rename", onClick: vi.fn() },
          { label: "Clone", onClick: vi.fn() },
          { label: "Delete", onClick: vi.fn(), danger: true },
        ]}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByText("Rename")).toBeTruthy();
    expect(screen.getByText("Clone")).toBeTruthy();
    expect(screen.getByText("Delete")).toBeTruthy();
  });

  it("calls onClick and onClose when item clicked", () => {
    const onClick = vi.fn();
    const onClose = vi.fn();
    render(
      <ContextMenu
        x={0}
        y={0}
        items={[{ label: "Rename", onClick }]}
        onClose={onClose}
      />,
    );
    fireEvent.click(screen.getByText("Rename"));
    expect(onClick).toHaveBeenCalled();
    expect(onClose).toHaveBeenCalled();
  });

  it("applies danger styling to danger items", () => {
    render(
      <ContextMenu
        x={0}
        y={0}
        items={[{ label: "Delete", onClick: vi.fn(), danger: true }]}
        onClose={vi.fn()}
      />,
    );
    const item = screen.getByText("Delete");
    expect(item.className).toContain("text-red");
  });

  it("disables non-applicable items", () => {
    const onClick = vi.fn();
    render(
      <ContextMenu
        x={0}
        y={0}
        items={[{ label: "Close Others", onClick, disabled: true }]}
        onClose={vi.fn()}
      />,
    );
    const item = screen.getByText("Close Others");
    fireEvent.click(item);
    expect(onClick).not.toHaveBeenCalled();
    expect(item.getAttribute("disabled")).toBe("");
  });
});
