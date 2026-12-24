import { beforeEach, describe, it, expect } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import ResizablePanel from "../ResizablePanel";

const panel = (mode: "side" | "full" | "hidden") => (
  <ResizablePanel storageKey="w" defaultPercent={34} mode={mode} label="Editor width"><div data-testid="child" /></ResizablePanel>
);
const outer = () => screen.getByTestId("child").parentElement as HTMLElement;

describe("ResizablePanel", () => {
  beforeEach(() => localStorage.clear());

  it("takes its share of the width; the bar moves with the arrow keys, inside its limits", () => {
    render(panel("side"));
    expect(outer().style.width).toBe("34%");
    const bar = screen.getByRole("separator", { name: "Editor width" });
    fireEvent.keyDown(bar, { key: "ArrowRight" });
    expect(outer().style.width).toBe("36%");
    for (let i = 0; i < 30; i += 1) fireEvent.keyDown(bar, { key: "ArrowLeft" });
    expect(outer().style.width).toBe("20%");
  });

  it("remembers the width in this browser", () => {
    localStorage.setItem("w", "50.5");
    render(panel("side"));
    expect(outer().style.width).toBe("50.5%");
  });

  it("fills the page alone, or stays loaded out of sight, without a bar", () => {
    const { rerender } = render(panel("full"));
    expect(outer().style.width).toBe("100%");
    rerender(panel("hidden"));
    expect(outer().className).toBe("hidden");
    expect(screen.queryByRole("separator")).toBeNull();
  });
});
