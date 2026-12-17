import { describe, it, expect } from "vitest";
import { defaultStrategy, defaultPortfolioConfig } from "../portfolio";
import type { PortfolioConfig } from "../portfolio";

describe("portfolio types", () => {
  it("defaultStrategy returns valid config", () => {
    const s = defaultStrategy();
    expect(s.name).toBe("Strategy_1");
    expect(s.side).toBe("long");
    expect(s.entry_setup).toBe("C > ma_20");
    expect(s.max_positions).toBe(5);
  });

  it("defaultPortfolioConfig returns valid config", () => {
    const p = defaultPortfolioConfig();
    expect(p.strategies).toHaveLength(1);
    expect(p.initial_capital).toBe(100000);
    expect(p.start_date).toBe("2020-01-01");
  });

  it("PortfolioConfig is JSON-serializable", () => {
    const p = defaultPortfolioConfig();
    const json = JSON.stringify(p);
    const parsed = JSON.parse(json) as PortfolioConfig;
    expect(parsed.strategies[0].name).toBe("Strategy_1");
  });
});
