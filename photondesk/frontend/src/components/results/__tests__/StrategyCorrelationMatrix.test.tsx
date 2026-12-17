import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import StrategyCorrelationMatrix from "../StrategyCorrelationMatrix";

// A's returns: +0.01,+0.02,-0.01 ; B is the exact negative ; C is 2x A (positive).
const CURVES: Record<string, number[]> = {
  Alpha: [100, 101, 103.02, 101.9898],
  Beta: [100, 99, 97.02, 97.9902],
  Gamma: [100, 102, 106.08, 103.9584],
};

describe("StrategyCorrelationMatrix", () => {
  it("renders an N x N grid with a unit diagonal (1.00)", () => {
    render(<StrategyCorrelationMatrix curvesByName={CURVES} />);
    const table = screen.getByTestId("correlation-matrix");
    const bodyRows = within(table).getAllByRole("row").slice(1); // drop header row
    expect(bodyRows).toHaveLength(3);

    // Each data row: 1 label cell + 3 value cells. Diagonal cell shows 1.00.
    bodyRows.forEach((row, i) => {
      const cells = within(row).getAllByRole("cell");
      expect(cells).toHaveLength(4);
      // cell[0] is the row label; diagonal value cell is at index i+1.
      // (L12 adds a decorative sign glyph, so the cell contains "1.00".)
      expect(cells[i + 1].textContent).toContain("1.00");
    });
  });

  it("shows -1.00 for anti-correlated strategies and +1.00 for correlated", () => {
    render(<StrategyCorrelationMatrix curvesByName={CURVES} />);
    const table = screen.getByTestId("correlation-matrix");
    const bodyRows = within(table).getAllByRole("row").slice(1);
    const alphaCells = within(bodyRows[0]).getAllByRole("cell");
    // Alpha vs Beta (col 2) = -1.00 ; Alpha vs Gamma (col 3) = +1.00
    expect(alphaCells[2].textContent).toContain("-1.00");
    expect(alphaCells[3].textContent).toContain("1.00");
  });

  it("shows a hint when fewer than two strategies", () => {
    render(<StrategyCorrelationMatrix curvesByName={{ Alpha: [100, 101] }} />);
    expect(screen.getByText(/at least two strategies/i)).toBeTruthy();
  });

  // L12 — accessibility: non-color-only encoding + ARIA.
  it("gives the matrix table an accessible role and label", () => {
    render(<StrategyCorrelationMatrix curvesByName={CURVES} />);
    expect(
      screen.getByRole("table", { name: /correlation/i }),
    ).toBeTruthy();
  });

  it("encodes the correlation sign/strength with a non-color glyph", () => {
    const { container } = render(<StrategyCorrelationMatrix curvesByName={CURVES} />);
    // Every value cell carries a sign glyph so positive vs negative is readable
    // without the diverging hue (3x3 = 9 cells).
    const glyphs = container.querySelectorAll('[data-testid="corr-glyph"]');
    expect(glyphs.length).toBe(9);
  });

  it("labels cells with the pair, value, and correlation direction", () => {
    render(<StrategyCorrelationMatrix curvesByName={CURVES} />);
    // Alpha vs Beta is -1.00 -> negative; Alpha vs Gamma is +1.00 -> positive.
    expect(screen.getByLabelText(/Alpha.*Beta.*-1\.00.*negative/i)).toBeTruthy();
    expect(screen.getByLabelText(/Alpha.*Gamma.*1\.00.*positive/i)).toBeTruthy();
  });
});
