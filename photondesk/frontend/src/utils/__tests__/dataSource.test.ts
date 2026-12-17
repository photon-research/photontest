import { describe, it, expect } from "vitest";
import { validateDataSourceInput, isDemoDataSource, DEMO_DATA_SOURCE } from "../dataSource";

describe("validateDataSourceInput", () => {
  it("rejects empty / whitespace-only input", () => {
    expect(validateDataSourceInput("").ok).toBe(false);
    expect(validateDataSourceInput("   ").ok).toBe(false);
  });

  it("accepts the demo_etf builtin", () => {
    const r = validateDataSourceInput("demo_etf");
    expect(r.ok).toBe(true);
    expect(r.value).toBe("demo_etf");
  });

  it("accepts a known provider-prefixed inline symbol list", () => {
    const r = validateDataSourceInput("flexdata:AAPL,MSFT");
    expect(r.ok).toBe(true);
    expect(r.value).toBe("flexdata:AAPL,MSFT");
  });

  it("accepts yfinance and binancevision prefixes", () => {
    expect(validateDataSourceInput("yfinance:SPY").ok).toBe(true);
    expect(validateDataSourceInput("binancevision:um").ok).toBe(true);
  });

  it("rejects an unknown provider prefix with a clear reason", () => {
    const r = validateDataSourceInput("bogus:AAPL");
    expect(r.ok).toBe(false);
    expect(r.error).toMatch(/provider/i);
  });

  it("rejects a provider prefix with an empty symbol", () => {
    const r = validateDataSourceInput("flexdata:");
    expect(r.ok).toBe(false);
    expect(r.error).toMatch(/symbol/i);
  });

  it("rejects symbols with invalid characters", () => {
    const r = validateDataSourceInput("flexdata:AA PL");
    expect(r.ok).toBe(false);
  });

  it("accepts a local file path", () => {
    const r = validateDataSourceInput("/data/spy.csv");
    expect(r.ok).toBe(true);
    expect(r.value).toBe("/data/spy.csv");
  });

  it("trims surrounding whitespace from the accepted value", () => {
    const r = validateDataSourceInput("  demo_etf  ");
    expect(r.ok).toBe(true);
    expect(r.value).toBe("demo_etf");
  });

  it("is case-insensitive about the provider prefix", () => {
    expect(validateDataSourceInput("FlexData:AAPL").ok).toBe(true);
  });
});

describe("isDemoDataSource (X30)", () => {
  it("exposes the canonical demo data-source id", () => {
    expect(DEMO_DATA_SOURCE).toBe("demo_etf");
  });

  it("recognizes the built-in demo (sample) dataset", () => {
    expect(isDemoDataSource("demo_etf")).toBe(true);
  });

  it("ignores surrounding whitespace", () => {
    expect(isDemoDataSource("  demo_etf  ")).toBe(true);
  });

  it("treats any real data source as non-demo", () => {
    expect(isDemoDataSource("flexdata:AAPL")).toBe(false);
    expect(isDemoDataSource("/data/spy.csv")).toBe(false);
    expect(isDemoDataSource("flexdata")).toBe(false);
    expect(isDemoDataSource("")).toBe(false);
  });
});
