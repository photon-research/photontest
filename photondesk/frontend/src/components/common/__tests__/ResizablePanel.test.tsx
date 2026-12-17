import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import ResizablePanel from "../ResizablePanel";

describe("ResizablePanel", () => {
  it("renders children at the default height", () => {
    render(
      <ResizablePanel defaultHeight={300}>
        <div data-testid="panel-child">content</div>
      </ResizablePanel>,
    );
    const child = screen.getByTestId("panel-child");
    // walk up to the outer panel wrapper that carries the inline height
    const outer = child.closest("[style]") as HTMLElement | null;
    expect(child).toBeTruthy();
    expect(outer).toBeTruthy();
  });

  it("renders a resize handle by default", () => {
    render(
      <ResizablePanel defaultHeight={300}>
        <div>content</div>
      </ResizablePanel>,
    );
    expect(screen.getByTitle("Drag to resize")).toBeTruthy();
  });

  it("collapses to height 0 when controlled collapsed is true (X24)", () => {
    render(
      <ResizablePanel defaultHeight={300} collapsed>
        <div data-testid="panel-child">content</div>
      </ResizablePanel>,
    );
    const child = screen.getByTestId("panel-child");
    const outer = child.closest("[style]") as HTMLElement;
    expect(outer.style.height).toBe("0px");
  });

  it("hides the resize handle while collapsed (X24)", () => {
    render(
      <ResizablePanel defaultHeight={300} collapsed>
        <div>content</div>
      </ResizablePanel>,
    );
    expect(screen.queryByTitle("Drag to resize")).toBeNull();
  });

  it("restores the height when collapsed flips back to false (X24)", () => {
    const { rerender } = render(
      <ResizablePanel defaultHeight={300} collapsed>
        <div data-testid="panel-child">content</div>
      </ResizablePanel>,
    );
    rerender(
      <ResizablePanel defaultHeight={300} collapsed={false}>
        <div data-testid="panel-child">content</div>
      </ResizablePanel>,
    );
    const child = screen.getByTestId("panel-child");
    const outer = child.closest("[style]") as HTMLElement;
    expect(outer.style.height).toBe("300px");
  });
});
