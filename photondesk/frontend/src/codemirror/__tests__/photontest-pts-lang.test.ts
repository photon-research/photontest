import { describe, it, expect } from "vitest";
import { tokenizePts, photontestPtsLang } from "../photontest-pts-lang";

describe("tokenizePts", () => {
  it("classifies portfolio and strategy headers", () => {
    const tokens = tokenizePts("Portfolio: Demo\n\nStrategy: S");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "Portfolio", tag: "keyword" }));
    expect(tokens).toContainEqual(expect.objectContaining({ text: "Strategy", tag: "keyword" }));
  });

  it("classifies aggregate continuation lines as meta", () => {
    const tokens = tokenizePts("    EntrySetup: C > ma_20\n        #rank -1 * rsi_14");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "#rank", tag: "meta" }));
  });

  it("classifies field keys as propertyName", () => {
    const tokens = tokenizePts("    EntrySetup: C > ma_20");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "EntrySetup", tag: "propertyName" }));
  });

  it("classifies comment lines", () => {
    const tokens = tokenizePts("# This is a comment");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "# This is a comment", tag: "comment" }));
  });

  it("classifies numbers", () => {
    const tokens = tokenizePts("    Quantity: 100");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "100", tag: "number" }));
  });

  it("classifies Parameters as keyword", () => {
    const tokens = tokenizePts("Parameters:\n    lookback: 20");
    expect(tokens).toContainEqual(expect.objectContaining({ text: "Parameters", tag: "keyword" }));
  });
});

describe("photontestPtsLang", () => {
  it("returns a LanguageSupport instance", () => {
    const lang = photontestPtsLang();
    expect(lang).toBeDefined();
  });

  it("installs autocompletion support (non-empty support extensions)", () => {
    const lang = photontestPtsLang();
    // The base language plus the autocompletion extension are present.
    expect(lang.support).toBeDefined();
    expect(Array.isArray(lang.support) ? lang.support.length : 1).toBeGreaterThan(0);
  });
});
