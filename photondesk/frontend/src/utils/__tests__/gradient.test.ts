import { describe, it, expect } from "vitest";
import {
  gradientBg,
  divergingBg,
  sequentialAlpha,
  divergingAlpha,
} from "../gradient";

describe("gradient (L6 centralized heatmap alpha)", () => {
  it("sequential gradient matches the previous StatsTable/RecentRunsTab formula", () => {
    // alpha = 0.2 + norm*0.1, hue = norm*145
    expect(gradientBg(0)).toBe("hsla(0, 65%, 40%, 0.2)");
    expect(gradientBg(1)).toBe(`hsla(145, 65%, 40%, ${0.2 + 0.1})`);
    expect(gradientBg(0.5)).toBe(`hsla(72.5, 65%, 40%, ${0.2 + 0.5 * 0.1})`);
  });

  it("clamps sequential norm to [0,1]", () => {
    expect(gradientBg(-1)).toBe(gradientBg(0));
    expect(gradientBg(5)).toBe(gradientBg(1));
  });

  it("diverging gradient matches the previous correlation formula", () => {
    // alpha = 0.15 + |v|*0.35, hue = ((v+1)/2)*145
    expect(divergingBg(-1)).toBe(`hsla(0, 65%, 40%, ${0.15 + 0.35})`);
    expect(divergingBg(1)).toBe(`hsla(145, 65%, 40%, ${0.15 + 0.35})`);
    expect(divergingBg(0)).toBe("hsla(72.5, 65%, 40%, 0.15)");
  });

  it("exposes the two named alpha ramps", () => {
    expect(sequentialAlpha(0)).toBeCloseTo(0.2);
    expect(sequentialAlpha(1)).toBeCloseTo(0.3);
    expect(divergingAlpha(0)).toBeCloseTo(0.15);
    expect(divergingAlpha(1)).toBeCloseTo(0.5);
  });
});
