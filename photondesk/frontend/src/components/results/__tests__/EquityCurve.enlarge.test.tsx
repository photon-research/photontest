import { expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import EquityCurve from "../EquityCurve";

it("has one Enlarge button for both halves, and marks the boxes that grow", () => {
  render(
    <div data-testid="block" data-enlarge-root>
      <EquityCurve script="s1" equitySeries={{ dates: ["2024-01-01", "2024-01-02", "2024-01-03"], curves: { Combined: [100, 90, 110] } }} />
    </div>,
  );
  expect(screen.getAllByRole("button", { name: "Export chart" })).toHaveLength(2);
  expect(document.querySelectorAll("[data-chart-panel] > [data-chart-box]")).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "Enlarge chart" }));
  expect(screen.getByTestId("block").hasAttribute("data-enlarged")).toBe(true);
});
