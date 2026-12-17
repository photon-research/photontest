import { describe, expect, it } from "vitest";
import { TEMPLATE_CATALOG } from "../catalog";
import {
  buildBlankPortfolioDraft,
  buildSessionCreateFromTemplate,
} from "../sessionFactory";
import type { PortfolioConfig } from "@/types/portfolio";

const asPortfolioConfig = (config: Record<string, unknown> | null | undefined): PortfolioConfig =>
  config as unknown as PortfolioConfig;

describe("template catalog", () => {
  it("includes the built-in starter examples", () => {
    expect(TEMPLATE_CATALOG.map((template) => template.id)).toEqual([
      "momentum-demo",
      "intraday-rth-demo",
      "always-in-single-instrument",
      "multi-etf-rotation",
      "rsi-mean-reversion",
      "atr-breakout",
    ]);
  });

  it("ships a bounded offline intraday session example", () => {
    const template = TEMPLATE_CATALOG.find((entry) => entry.id === "intraday-rth-demo");
    expect(template?.data_source).toBe("demo_intraday");
    expect(template?.session.start_date).toBe("2024-01-02");
    expect(template?.session.end_date).toBe("2024-01-31");
    expect(template?.session.engine_options).toMatchObject({
      asset_class: "equity",
      timeframe: "5m",
      timezone: "America/New_York",
    });
    expect(template?.session.engine_options).not.toHaveProperty("session_policy");
    expect(template?.session.engine_options).not.toHaveProperty("bar_completion_policy");
  });

  it("expands the catalog with RSI mean-reversion and ATR breakout strategies", () => {
    const rsi = TEMPLATE_CATALOG.find((t) => t.id === "rsi-mean-reversion");
    const atr = TEMPLATE_CATALOG.find((t) => t.id === "atr-breakout");

    expect(rsi).toBeDefined();
    expect(atr).toBeDefined();

    // RSI and breakout templates come from the same serialized configs used
    // by the source preset registry and installed example catalog.
    const rsiStrategy = rsi!.session.portfolio_config.strategies[0];
    expect(rsiStrategy.entry_setup).toBe("(rsi_14 < 30) & (C < ma_20)");
    expect(rsiStrategy.exit_rule).toBe("(rsi_14 > 50) | (bars_held >= 10)");
    expect(rsi!.tags).toContain("mean-reversion");

    // ATR breakout uses the canonical close-high trailing stop and fixed ETF basket.
    const atrStrategy = atr!.session.portfolio_config.strategies[0];
    expect(atrStrategy.entry_setup).toBe("C > HHV(H, 20)[1]");
    expect(atrStrategy.exit_rule).toContain("close_high_since_entry - 2 * atr_14");
    expect(atr!.complexity).toBe("advanced");
    expect(atr!.tags).toContain("breakout");
    expect(atr!.data_source).toBe("yfinance:SPY,QQQ,IWM,EFA");
  });

  it("offers diverse data sources beyond demo_etf", () => {
    const sources = new Set(TEMPLATE_CATALOG.map((t) => t.data_source));
    expect(sources.size).toBeGreaterThan(1);
    // demo_etf must remain present so a fresh, offline install always has a
    // runnable example.
    expect(sources.has("demo_etf")).toBe(true);
  });

  it("keeps exactly one recommended template (the first-launch demo)", () => {
    const recommended = TEMPLATE_CATALOG.filter((t) => t.recommended);
    expect(recommended).toHaveLength(1);
    expect(recommended[0].id).toBe("momentum-demo");
  });
});

describe("sessionFactory", () => {
  it("clones a built-in template into a runnable session payload", () => {
    const template = TEMPLATE_CATALOG.find((entry) => entry.id === "momentum-demo");

    expect(template).toBeDefined();

    const session = buildSessionCreateFromTemplate(template!, 7);

    expect(session.workspace_id).toBe(7);
    expect(session.name).toBe("MomentumDemo");
    expect(session.data_source).toBe("demo_etf");
    expect(asPortfolioConfig(session.portfolio_config).strategies).toHaveLength(1);
    expect(asPortfolioConfig(session.portfolio_config).strategies[0].name).toBe("MomentumDemo");
    expect(session.notes).toContain("starter");

    if (session.portfolio_config) {
      asPortfolioConfig(session.portfolio_config).strategies[0].name = "Changed";
    }

    expect(asPortfolioConfig(template!.session.portfolio_config).strategies[0].name).toBe("MomentumDemo");
  });

  it("builds a blank portfolio draft as a scaffold instead of an empty shell", () => {
    const session = buildBlankPortfolioDraft(2);

    expect(session.workspace_id).toBe(2);
    expect(session.name).toBe("Blank PTS Script");
    expect(asPortfolioConfig(session.portfolio_config).strategies).toHaveLength(1);
    expect(asPortfolioConfig(session.portfolio_config).strategies[0].name).toBeTruthy();
    expect(session.data_source).toBe("demo_etf");
    expect(session.start_date).toBe("2020-01-01");
    expect(session.end_date).toBe("2024-01-01");
    expect(session.notes).toContain("starter");
  });
});
