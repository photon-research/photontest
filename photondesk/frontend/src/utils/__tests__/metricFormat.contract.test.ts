// frontend/src/utils/__tests__/metricFormat.contract.test.ts
//
// F1b — the metric-units contract + derived-metric normalization layer.
//
// `normalizeDisplayMetrics` passes engine values through (B6), rescales only the
// recognisable legacy MAR unit bug, and never invents 0 for missing values.

import { describe, it, expect } from "vitest";

import { normalizeDisplayMetrics } from "../metricFormat";

// The single source of truth — the same snapshot the backend drift test pins.
import golden from "../../../../backend/tests/golden/demo_run_shape.json";

const goldenMetrics = golden.metrics as Record<string, number | null> as Record<string, number>;

describe("normalizeDisplayMetrics — engine values are the source of truth (B6)", () => {
  it("passes the engine's MAR and Calmar through for the golden run", () => {
    const norm = normalizeDisplayMetrics(goldenMetrics);
    expect(norm.Calmar).toBe(goldenMetrics.Calmar);
    expect(norm.MAR).toBe(goldenMetrics.MAR);
    // and the engine value already equals ROR% / |MaxDD%|
    const expected = (goldenMetrics.CAGR * 100) / Math.abs(goldenMetrics.MaxDD);
    expect(norm.MAR).toBeCloseTo(expected, 6);
  });

  it("does not overwrite an engine MAR that differs from full-period CAGR/MaxDD", () => {
    const norm = normalizeDisplayMetrics({ CAGR: 0.1, ROR: 0.1, MaxDD: 10, MAR: 0.7, Calmar: 0.7 });
    expect(norm.MAR).toBe(0.7);
    expect(norm.Calmar).toBe(0.7);
  });

  it("rescales the legacy (pre 2026-08) MAR that is 100x too small", () => {
    const norm = normalizeDisplayMetrics({ CAGR: 0.05, ROR: 0.05, MaxDD: 10, MAR: 0.005, Calmar: 0.0018 });
    expect(norm.MAR).toBeCloseTo(0.5, 9);
    expect(norm.Calmar).toBeCloseTo(0.5, 9);
  });

  it("keeps missing values missing instead of inventing 0", () => {
    const norm = normalizeDisplayMetrics({ Sharpe: 1.2, ProfitFactor: null });
    expect(norm.Calmar).toBeUndefined();
    expect(norm.MAR).toBeUndefined();
    expect("ProfitFactor" in norm).toBe(false);
    expect(normalizeDisplayMetrics({ CAGR: NaN, MaxDD: 12 }).CAGR).toBeUndefined();
  });

  it("returns a NEW object and passes through all other keys untouched", () => {
    const input: Record<string, number> = { CAGR: 0.04, MaxDD: 20, Sharpe: 1.42, PctWins: 0.41 };
    const norm = normalizeDisplayMetrics(input);
    expect(norm).not.toBe(input);
    expect(norm).toEqual(input);
  });

  it("handles a null/undefined metrics object gracefully", () => {
    expect(normalizeDisplayMetrics(null)).toEqual({});
    expect(normalizeDisplayMetrics(undefined)).toEqual({});
  });
});
