import { describe, it, expect } from "vitest";


import {
  SERIES_PALETTE,
  CB_SAFE_PALETTE,
  colorForIndex,
  paletteFor,
} from "../seriesPalette";

describe("seriesPalette", () => {
  it("colorForIndex returns the palette entry at i", () => {
    SERIES_PALETTE.forEach((c, i) => {
      expect(colorForIndex(i)).toBe(c);
    });
  });

  it("colorForIndex wraps modulo the palette length", () => {
    const n = SERIES_PALETTE.length;
    expect(colorForIndex(n)).toBe(SERIES_PALETTE[0]);
    expect(colorForIndex(n + 3)).toBe(SERIES_PALETTE[3]);
  });

  // L12: colorblind-safe palette option.
  it("CB_SAFE_PALETTE is non-empty and all hex colors", () => {
    expect(CB_SAFE_PALETTE.length).toBeGreaterThan(0);
    CB_SAFE_PALETTE.forEach((c) => expect(c).toMatch(/^#[0-9a-fA-F]{6}$/));
  });

  it("paletteFor(false) is the default palette, paletteFor(true) is CB-safe", () => {
    expect(paletteFor(false)).toBe(SERIES_PALETTE);
    expect(paletteFor(true)).toBe(CB_SAFE_PALETTE);
  });

  it("colorForIndex selects from CB_SAFE_PALETTE when colorBlindSafe is true", () => {
    const n = CB_SAFE_PALETTE.length;
    expect(colorForIndex(0, true)).toBe(CB_SAFE_PALETTE[0]);
    expect(colorForIndex(n, true)).toBe(CB_SAFE_PALETTE[0]);
    expect(colorForIndex(n + 2, true)).toBe(CB_SAFE_PALETTE[2]);
  });

});
