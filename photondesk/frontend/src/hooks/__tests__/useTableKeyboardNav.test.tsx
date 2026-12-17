import { describe, it, expect, vi } from "vitest";
import { render, fireEvent } from "@testing-library/react";
import { useTableKeyboardNav } from "../useTableKeyboardNav";

function Harness({ count, onActivate }: { count: number; onActivate: (i: number) => void }) {
  const { activeIndex, handleKeyDown } = useTableKeyboardNav(count, onActivate);
  return (
    <div data-testid="grid" tabIndex={0} onKeyDown={handleKeyDown}>
      <span data-testid="active">{activeIndex}</span>
    </div>
  );
}

describe("useTableKeyboardNav", () => {
  it("j/ArrowDown advances, k/ArrowUp retreats, clamped to [0, count-1]", () => {
    const { getByTestId } = render(<Harness count={3} onActivate={vi.fn()} />);
    const grid = getByTestId("grid");
    const active = () => getByTestId("active").textContent;

    expect(active()).toBe("0");
    fireEvent.keyDown(grid, { key: "j" });
    expect(active()).toBe("1");
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    expect(active()).toBe("2");
    // Clamped at the last row.
    fireEvent.keyDown(grid, { key: "j" });
    expect(active()).toBe("2");
    fireEvent.keyDown(grid, { key: "k" });
    expect(active()).toBe("1");
    fireEvent.keyDown(grid, { key: "ArrowUp" });
    expect(active()).toBe("0");
    // Clamped at the first row.
    fireEvent.keyDown(grid, { key: "k" });
    expect(active()).toBe("0");
  });

  it("Enter activates the current index", () => {
    const onActivate = vi.fn();
    const { getByTestId } = render(<Harness count={3} onActivate={onActivate} />);
    const grid = getByTestId("grid");
    fireEvent.keyDown(grid, { key: "j" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onActivate).toHaveBeenCalledWith(1);
  });

  it("does nothing when there are no rows", () => {
    const onActivate = vi.fn();
    const { getByTestId } = render(<Harness count={0} onActivate={onActivate} />);
    const grid = getByTestId("grid");
    fireEvent.keyDown(grid, { key: "j" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onActivate).not.toHaveBeenCalled();
    expect(getByTestId("active").textContent).toBe("0");
  });
});
