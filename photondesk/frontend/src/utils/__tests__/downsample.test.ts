import { describe, it, expect } from "vitest";
import {
  lttbIndices,
  downsampleSeries,
  downsampleXY,
  DEFAULT_DOWNSAMPLE_CAP,
} from "../downsample";

function makeWave(n: number): number[] {
  // A sine-ish wave with a sharp global min and max planted far apart (in
  // separate LTTB buckets) so we can assert extrema survive downsampling. LTTB
  // keeps one point per bucket, so opposite extrema must fall in distinct
  // buckets to both be retained — which is the realistic equity-curve case.
  const y = Array.from({ length: n }, (_, i) => Math.sin(i / 7) * 10 + i * 0.01);
  MAX_AT = Math.floor(n / 3);
  MIN_AT = Math.floor((2 * n) / 3);
  y[MAX_AT] = 1e6; // global max spike
  y[MIN_AT] = -1e6; // global min spike
  return y;
}

let MAX_AT = 0;
let MIN_AT = 0;

describe("downsample - lttbIndices", () => {
  it("passes through unchanged when series already fits the threshold", () => {
    const y = [1, 2, 3, 4, 5];
    expect(lttbIndices(y, 10)).toEqual([0, 1, 2, 3, 4]);
    expect(lttbIndices(y, 5)).toEqual([0, 1, 2, 3, 4]);
  });

  it("passes through when threshold < 3 (cannot bucket)", () => {
    const y = makeWave(100);
    expect(lttbIndices(y, 2)).toHaveLength(100);
  });

  it("returns exactly `threshold` indices when downsampling", () => {
    const y = makeWave(10000);
    const idx = lttbIndices(y, 500);
    expect(idx).toHaveLength(500);
  });

  it("returns strictly increasing, in-bounds indices", () => {
    const y = makeWave(10000);
    const idx = lttbIndices(y, 500);
    for (let i = 1; i < idx.length; i++) {
      expect(idx[i]).toBeGreaterThan(idx[i - 1]);
    }
    expect(idx[0]).toBe(0);
    expect(idx[idx.length - 1]).toBe(y.length - 1);
  });
});

describe("downsample - downsampleSeries", () => {
  it("caps output to <= threshold", () => {
    const y = makeWave(50000);
    const out = downsampleSeries(y, 5000);
    expect(out.length).toBeLessThanOrEqual(5000);
  });

  it("uses DEFAULT_DOWNSAMPLE_CAP (5000) by default", () => {
    const y = makeWave(50000);
    const out = downsampleSeries(y);
    expect(DEFAULT_DOWNSAMPLE_CAP).toBe(5000);
    expect(out.length).toBeLessThanOrEqual(5000);
  });

  it("preserves the first and last data points", () => {
    const y = makeWave(20000);
    const out = downsampleSeries(y, 1000);
    expect(out[0]).toBe(y[0]);
    expect(out[out.length - 1]).toBe(y[y.length - 1]);
  });

  it("preserves global extrema (the planted min/max spikes survive)", () => {
    const y = makeWave(20000);
    const out = downsampleSeries(y, 1000);
    expect(Math.max(...out)).toBe(1e6);
    expect(Math.min(...out)).toBe(-1e6);
  });

  it("returns the same array reference when within the cap (no copy)", () => {
    const y = [1, 2, 3];
    expect(downsampleSeries(y, 5000)).toBe(y);
  });
});

describe("downsample - downsampleXY", () => {
  it("caps both x and y to <= threshold and keeps them aligned", () => {
    const n = 30000;
    const x = Array.from({ length: n }, (_, i) =>
      new Date(Date.UTC(2000, 0, 1 + i)).toISOString().slice(0, 10),
    );
    const y = makeWave(n);
    const out = downsampleXY(x, y, 5000);
    expect(out.x.length).toBeLessThanOrEqual(5000);
    expect(out.y.length).toBe(out.x.length);
  });

  it("preserves first + last x and y", () => {
    const n = 30000;
    const x = Array.from({ length: n }, (_, i) => i);
    const y = makeWave(n);
    const out = downsampleXY(x, y, 2000);
    expect(out.x[0]).toBe(x[0]);
    expect(out.y[0]).toBe(y[0]);
    expect(out.x[out.x.length - 1]).toBe(x[x.length - 1]);
    expect(out.y[out.y.length - 1]).toBe(y[y.length - 1]);
  });

  it("preserves extrema and keeps x/y paired at extrema", () => {
    const n = 30000;
    const x = Array.from({ length: n }, (_, i) => i);
    const y = makeWave(n);
    const out = downsampleXY(x, y, 2000);
    const maxAt = out.y.indexOf(1e6);
    const minAt = out.y.indexOf(-1e6);
    expect(maxAt).toBeGreaterThanOrEqual(0);
    expect(minAt).toBeGreaterThanOrEqual(0);
    // The x value at the kept extremum must equal the original index where the
    // spike was planted (x === original index in this fixture).
    expect(out.x[maxAt]).toBe(MAX_AT);
    expect(out.x[minAt]).toBe(MIN_AT);
  });

  it("passes through unchanged below the threshold", () => {
    const x = ["a", "b", "c"];
    const y = [1, 2, 3];
    const out = downsampleXY(x, y, 5000);
    expect(out.x).toBe(x);
    expect(out.y).toBe(y);
  });

  it("keeps gaps as gaps and never reads a missing value as 0", () => {
    const n = 10000;
    const x = Array.from({ length: n }, (_, i) => i);
    const y = x.map((i) => (i < 1000 || (i >= 4000 && i < 4010) || i >= 9900 ? null : 100 + Math.sin(i)));
    const out = downsampleXY(x, y, 2000);
    expect(out.x.length).toBeLessThanOrEqual(2000);
    expect(out.y).toEqual(out.x.map((i) => y[i]));
    expect(out.x.filter((i) => y[i] === null)).toEqual([0, 4000, 9900]);
    // The bars next to each gap stay, so the line breaks where the prices do.
    for (const edge of [1000, 3999, 4010, 9899]) expect(out.x).toContain(edge);
  });
});
