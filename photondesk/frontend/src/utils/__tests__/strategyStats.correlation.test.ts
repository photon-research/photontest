import { describe, it, expect } from "vitest";
import { correlationMatrix } from "../strategyStats";

describe("correlationMatrix", () => {
  const A = [0.01, 0.02, -0.01];
  const B = [-0.01, -0.02, 0.01];

  it("has a unit diagonal and is symmetric", () => {
    const { names, matrix } = correlationMatrix({ A, B });
    expect(names).toEqual(["A", "B"]);
    expect(matrix[0][0]).toBeCloseTo(1, 4);
    expect(matrix[1][1]).toBeCloseTo(1, 4);
    expect(matrix[0][1]).toBeCloseTo(matrix[1][0], 4);
  });

  it("returns -1 for return series that are exact negatives", () => {
    const { matrix } = correlationMatrix({ A, B });
    expect(matrix[0][1]).toBeCloseTo(-1, 4);
  });

  it("returns +1 for a positively-correlated pair", () => {
    // C's returns are 2x A's returns -> perfectly positively correlated.
    const C = [0.02, 0.04, -0.02];
    const { matrix } = correlationMatrix({ A, C });
    expect(matrix[0][1]).toBeCloseTo(1, 4);
  });

  it("guards zero-variance (constant) curves by returning 0", () => {
    const flat = [0, 0, null];
    const { matrix } = correlationMatrix({ A, flat });
    expect(matrix[0][1]).toBe(0);
    expect(matrix[1][0]).toBe(0);
  });
});
