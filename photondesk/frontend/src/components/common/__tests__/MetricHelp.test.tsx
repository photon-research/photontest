import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import MetricHelp from "../MetricHelp";

const TEXT = "Largest peak-to-trough decline";

function rect(left: number, top: number, width: number, height: number): DOMRect {
  return { left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}) };
}

describe("MetricHelp", () => {
  it("is plain text without a description", () => {
    render(<MetricHelp label="Max DD" className="x" />);
    expect(screen.queryByRole("button")).toBeNull();
    expect(screen.getByText("Max DD").className).toBe("x");
  });

  it("a click shows the description outside the card, a second click hides it", () => {
    const onCard = vi.fn();
    const { container } = render(<div onClick={onCard}><MetricHelp label="Max DD" description={TEXT} /></div>);
    const button = screen.getByRole("button", { name: "Max DD" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(button);
    const tip = screen.getByRole("tooltip");
    expect(tip.textContent).toBe(TEXT);
    expect(container.contains(tip)).toBe(false);
    expect(button.getAttribute("aria-describedby")).toBe(tip.id);
    fireEvent.mouseDown(tip);
    fireEvent.click(tip);
    expect(screen.getByRole("tooltip")).toBeTruthy();
    fireEvent.click(button);
    expect(screen.queryByRole("tooltip")).toBeNull();
    expect(onCard).not.toHaveBeenCalled();
  });

  it("Escape closes it, gives the focus back and goes no further", () => {
    const outer = vi.fn();
    render(<div onKeyDown={outer}><MetricHelp label="Max DD" description={TEXT} /><input /></div>);
    const button = screen.getByRole("button", { name: "Max DD" });
    fireEvent.click(button);
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape" });
    expect(screen.queryByRole("tooltip")).toBeNull();
    expect(document.activeElement).toBe(button);
    expect(outer).not.toHaveBeenCalled();
  });

  it("a click outside and a scroll close it", () => {
    render(<div><MetricHelp label="Max DD" description={TEXT} /><p>outside</p></div>);
    const button = screen.getByRole("button", { name: "Max DD" });
    fireEvent.click(button);
    fireEvent.mouseDown(screen.getByText("outside"));
    expect(screen.queryByRole("tooltip")).toBeNull();
    fireEvent.click(button);
    fireEvent.scroll(window);
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("stays inside the screen: shifted left at the right edge, above the label at the bottom", () => {
    const label = rect(window.innerWidth - 40, window.innerHeight - 20, 30, 12);
    const spy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      return this.getAttribute("role") === "tooltip" ? rect(0, 0, 200, 50) : label;
    });
    render(<MetricHelp label="Max DD" description={TEXT} />);
    fireEvent.click(screen.getByRole("button", { name: "Max DD" }));
    const tip = screen.getByRole("tooltip");
    expect(tip.style.left).toBe(`${window.innerWidth - 208}px`);
    expect(tip.style.top).toBe(`${window.innerHeight - 20 - 4 - 50}px`);
    spy.mockRestore();
  });
});
