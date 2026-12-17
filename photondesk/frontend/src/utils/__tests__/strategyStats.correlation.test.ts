import { describe, it, expect } from "vitest";
import { computeReturns, correlationMatrix } from "../strategyStats";

describe("computeReturns", () => {
  it("computes simple pct change between consecutive points", () => {
    const r = computeReturns([100, 101, 103.02, 101.9898]);
    expect(r).toHaveLength(3);
    expect(r[0]).toBeCloseTo(0.01, 6);
    expect(r[1]).toBeCloseTo(0.02, 6);
    expect(r[2]).toBeCloseTo(-0.01, 6);
  });

  it("returns empty array for a single-point curve", () => {
    expect(computeReturns([100])).toEqual([]);
  });
});

describe("correlationMatrix", () => {
  // A's returns: +0.01, +0.02, -0.01 ; B's returns are the exact negatives.
  const A = [100, 101, 103.02, 101.9898];
  const B = [100, 99, 97.02, 97.9902];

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
    const C = [100, 102, 106.08, 103.9584];
    const { matrix } = correlationMatrix({ A, C });
    expect(matrix[0][1]).toBeCloseTo(1, 4);
  });

  it("guards zero-variance (constant) curves by returning 0", () => {
    const flat = [100, 100, 100, 100];
    const { matrix } = correlationMatrix({ A, flat });
    expect(matrix[0][1]).toBe(0);
    expect(matrix[1][0]).toBe(0);
  });
});
