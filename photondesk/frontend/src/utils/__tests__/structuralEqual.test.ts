import { describe, it, expect } from "vitest";
import { structuralEqual } from "../structuralEqual";

describe("structuralEqual", () => {
  it("treats identical primitives as equal", () => {
    expect(structuralEqual(1, 1)).toBe(true);
    expect(structuralEqual("a", "a")).toBe(true);
    expect(structuralEqual(true, true)).toBe(true);
    expect(structuralEqual(null, null)).toBe(true);
    expect(structuralEqual(undefined, undefined)).toBe(true);
  });

  it("treats differing primitives as not equal", () => {
    expect(structuralEqual(1, 2)).toBe(false);
    expect(structuralEqual("a", "b")).toBe(false);
    expect(structuralEqual(null, undefined)).toBe(false);
    expect(structuralEqual(0, false as unknown)).toBe(false);
  });

  it("is insensitive to object key order (the JSON.stringify failure mode)", () => {
    const a = { x: 1, y: 2 };
    const b = { y: 2, x: 1 };
    // JSON.stringify(a) !== JSON.stringify(b) here, but structurally they match.
    expect(JSON.stringify(a) === JSON.stringify(b)).toBe(false);
    expect(structuralEqual(a, b)).toBe(true);
  });

  it("compares nested objects/arrays deeply regardless of key order", () => {
    const a = { strategies: [{ name: "s", entry: "x > 0", weights: { a: 1, b: 2 } }], cap: 100 };
    const b = { cap: 100, strategies: [{ entry: "x > 0", weights: { b: 2, a: 1 }, name: "s" }] };
    expect(structuralEqual(a, b)).toBe(true);
  });

  it("detects a real value change inside a nested structure", () => {
    const a = { strategies: [{ name: "s", entry: "x > 0" }] };
    const b = { strategies: [{ name: "s", entry: "x > 1" }] };
    expect(structuralEqual(a, b)).toBe(false);
  });

  it("detects differing array length / order", () => {
    expect(structuralEqual([1, 2, 3], [1, 2])).toBe(false);
    expect(structuralEqual([1, 2, 3], [3, 2, 1])).toBe(false);
    expect(structuralEqual([1, 2, 3], [1, 2, 3])).toBe(true);
  });

  it("distinguishes array from object", () => {
    expect(structuralEqual([], {})).toBe(false);
    expect(structuralEqual({ 0: "a", length: 1 }, ["a"])).toBe(false);
  });

  it("detects extra/missing keys", () => {
    expect(structuralEqual({ a: 1 }, { a: 1, b: 2 })).toBe(false);
    expect(structuralEqual({ a: 1, b: 2 }, { a: 1 })).toBe(false);
  });

  it("treats undefined-valued and absent keys distinctly", () => {
    expect(structuralEqual({ a: undefined }, {})).toBe(false);
  });

  it("treats NaN as equal to NaN", () => {
    expect(structuralEqual(NaN, NaN)).toBe(true);
    expect(structuralEqual({ x: NaN }, { x: NaN })).toBe(true);
  });
});
