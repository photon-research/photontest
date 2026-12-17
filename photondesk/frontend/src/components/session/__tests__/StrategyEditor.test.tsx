import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import StrategyEditor, { detectAdvancedFeatures } from "../StrategyEditor";
import { defaultStrategy, defaultPortfolioConfig } from "@/types/portfolio";

vi.mock("@/api/client", () => ({
  apiGet: vi.fn().mockResolvedValue({
    execution_boundary: "trusted_local_unsandboxed",
    strategies: [{
      strategy_id: "photontest.example.moving_average",
      strategy_version: "1",
      content_sha256: "abc",
      parameter_schema: { lookback: { type: "int", default: 20, minimum: 2, maximum: 500, choices: null, description: "MA bars" } },
      required_timeframes: ["1d"],
      warmup_bars: 20,
      signal_timing: "bar_close",
      decision_timing: "next_bar_open",
      trust: "trusted_local_unsandboxed",
      live_support: "unsupported_until_separately_certified",
    }],
  }),
}));

vi.mock("../StrategyCard", () => ({
  default: ({ strategy, index, onRemove }: any) => (
    <div data-testid={`card-${index}`}>
      <input defaultValue={strategy.name} />
      <button onClick={() => onRemove(index)}>remove</button>
    </div>
  ),
}));

describe("StrategyEditor", () => {
  it("renders strategy cards", () => {
    render(
      <StrategyEditor
        strategies={[defaultStrategy(), { ...defaultStrategy(), name: "Strat_2" }]}
        onChange={vi.fn()}
      />,
    );
    expect(screen.getByTestId("card-0")).toBeTruthy();
    expect(screen.getByTestId("card-1")).toBeTruthy();
  });

  it("renders Add Strategy button", () => {
    render(<StrategyEditor strategies={[defaultStrategy()]} onChange={vi.fn()} />);
    expect(screen.getByText("+ Add Strategy")).toBeTruthy();
  });

  it("calls onChange with new strategy when Add clicked", () => {
    const fn = vi.fn();
    render(<StrategyEditor strategies={[defaultStrategy()]} onChange={fn} />);
    fireEvent.click(screen.getByText("+ Add Strategy"));
    expect(fn).toHaveBeenCalledWith(expect.arrayContaining([
      expect.objectContaining({ name: "Strategy_1" }),
      expect.objectContaining({ name: "Strategy_2" }),
    ]));
  });

  it("shows empty state when no strategies", () => {
    render(<StrategyEditor strategies={[]} onChange={vi.fn()} />);
    expect(screen.getByText(/no strategies/i)).toBeTruthy();
  });

  it("shows advanced features notice when portfolio uses parameters", () => {
    const config = {
      ...defaultPortfolioConfig(),
      parameters: { lookback: 20 },
    };
    render(
      <StrategyEditor
        strategies={config.strategies}
        onChange={vi.fn()}
        portfolioConfig={config as any}
      />,
    );
    expect(screen.getByText(/Advanced source features detected/i)).toBeTruthy();
    expect(screen.getByTestId("advanced-features-notice")).toBeTruthy();
  });

  it("renders registered Python strategies in the guided editor", () => {
    const config = {
      ...defaultPortfolioConfig(),
      strategies: [{ ...defaultStrategy(), strategy_type: "python" } as any],
    };
    render(
      <StrategyEditor
        strategies={config.strategies}
        onChange={vi.fn()}
        portfolioConfig={config as any}
      />,
    );
    expect(screen.getByTestId("python-card-0")).toBeTruthy();
    expect(screen.queryByTestId("advanced-features-notice")).toBeNull();
  });

  it("renders normally when no advanced features", () => {
    const config = defaultPortfolioConfig();
    render(
      <StrategyEditor
        strategies={config.strategies}
        onChange={vi.fn()}
        portfolioConfig={config}
      />,
    );
    expect(screen.queryByTestId("advanced-features-notice")).toBeNull();
  });
});

describe("detectAdvancedFeatures", () => {
  it("returns empty for simple config", () => {
    expect(detectAdvancedFeatures(defaultPortfolioConfig())).toEqual([]);
  });

  it("detects parameters", () => {
    const config = { ...defaultPortfolioConfig(), parameters: { x: 1 } } as any;
    expect(detectAdvancedFeatures(config)).toContain("parameters");
  });

  it("detects setup_skip", () => {
    const config = {
      ...defaultPortfolioConfig(),
      strategies: [{ ...defaultStrategy(), setup_skip: "rsi_14 > 70" } as any],
    };
    expect(detectAdvancedFeatures(config)).toContain("setup_skip");
  });
});
