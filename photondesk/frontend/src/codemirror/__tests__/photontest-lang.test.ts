import { describe, it, expect } from "vitest";
import {
  photontestLang,
  photontestCompletions,
  expressionCompletionSource,
} from "../photontest-lang";

describe("photontestLang", () => {
  it("exports a LanguageSupport instance", () => {
    const lang = photontestLang();
    expect(lang).toBeDefined();
    expect(lang.extension).toBeDefined();
  });
});

describe("expressionCompletionSource", () => {
  it("is exported as a reusable completion source function", () => {
    expect(typeof expressionCompletionSource).toBe("function");
  });
});

describe("photontestCompletions", () => {
  it("returns completions for function prefix", () => {
    const result = photontestCompletions("RS");
    expect(result.some((c) => c.label === "RSI")).toBe(true);
  });

  it("returns variable completions", () => {
    const result = photontestCompletions("");
    const labels = result.map((c) => c.label);
    expect(labels).toContain("C");
    expect(labels).toContain("O");
    expect(labels).toContain("H");
    expect(labels).toContain("L");
    expect(labels).toContain("V");
  });

  it("returns indicator completions", () => {
    const result = photontestCompletions("ma");
    expect(result.some((c) => c.label.startsWith("ma_"))).toBe(true);
  });

  it("is case-insensitive for functions", () => {
    const upper = photontestCompletions("RS");
    const lower = photontestCompletions("rs");
    expect(upper.length).toBe(lower.length);
  });
});
