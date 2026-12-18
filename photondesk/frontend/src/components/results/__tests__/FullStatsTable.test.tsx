import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import FullStatsTable from "../FullStatsTable";
import { normalizeDisplayMetrics, formatMetric } from "@/utils/metricFormat";
import type { BenchmarkMetrics } from "@/types/run";

// A rich metric set mirroring what the backend adapter emits.
const RICH_METRICS = {
  NetProfit: 23456,
  CAGR: 0.0544,
  MaxDD: 10.695,
  Sharpe: 0.6684,
  Sortino: 0.91,
  UlcerIndex: 4.2,
  MAR: 0.51,
  VaR99: 2.3,
  Skew: -0.15,
  PctWins: 0.40625,
  Expectancy: 0.6952,
  ProfitFactor: 1.62,
  TharpSQN: 1.34,
  MAE: 1.1,
  MFE: 3.7,
  Trades: 142,
  AvgExposure: 38.72,
};

describe("FullStatsTable", () => {
  it("renders grouped sections for present metrics", () => {
    render(<FullStatsTable metrics={RICH_METRICS} />);
    const table = screen.getByTestId("full-stats-table");
    expect(within(table).getByText("Return")).toBeTruthy();
    expect(within(table).getByText("Risk")).toBeTruthy();
    expect(within(table).getByText("Trade")).toBeTruthy();
  });

  it("shows the rich/less-common metrics that the KPI cards omit", () => {
    render(<FullStatsTable metrics={RICH_METRICS} />);
    expect(screen.getByText("Ulcer Index")).toBeTruthy();
    expect(screen.getByText("MAR")).toBeTruthy();
    expect(screen.getByText("SQN")).toBeTruthy();
    expect(screen.getByText("MAE")).toBeTruthy();
    expect(screen.getByText("MFE")).toBeTruthy();
  });

  it("places each metric in its registry group", () => {
    const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
    const returnSection = container.querySelector('[data-group="Return"]')!;
    const riskSection = container.querySelector('[data-group="Risk"]')!;
    const tradeSection = container.querySelector('[data-group="Trade"]')!;
    expect(returnSection.querySelector('[data-metric="CAGR"]')).toBeTruthy();
    expect(riskSection.querySelector('[data-metric="UlcerIndex"]')).toBeTruthy();
    expect(tradeSection.querySelector('[data-metric="TharpSQN"]')).toBeTruthy();
  });

  it("formats values through the central registry", () => {
    render(<FullStatsTable metrics={RICH_METRICS} />);
    // CAGR fraction ×100, MaxDD already a percent, Expectancy already a percent.
    expect(screen.getByText("5.44%")).toBeTruthy();
    expect(screen.getByText("10.70%")).toBeTruthy();
    expect(screen.getByText("0.70%")).toBeTruthy(); // Expectancy
    expect(screen.getByText("40.6%")).toBeTruthy(); // PctWins
  });

  // FF1: Calmar/MAR must render the SAME unit-corrected magnitude KpiCards
  // shows (CAGR*100 / |MaxDD|), not the raw ~100×-too-small engine value.
  // FullStatsTable must consume normalizeDisplayMetrics — the single F1b
  // normalizer — so the Overview view never disagrees with itself.
  describe("Calmar/MAR come from the engine (B6)", () => {
    it("renders the engine values unchanged", () => {
      const { container } = render(
        <FullStatsTable metrics={{ CAGR: 0.0544, ROR: 0.0544, MaxDD: 10.695, Calmar: 0.7, MAR: 0.7 }} />,
      );
      expect(container.querySelector("[data-metric='Calmar'] td:nth-child(2)")?.textContent).toBe("0.70");
      expect(container.querySelector("[data-metric='MAR'] td:nth-child(2)")?.textContent).toBe("0.70");
    });

    it("rescales a legacy run's MAR that is 100x too small", () => {
      const legacy = { CAGR: 0.0544, ROR: 0.0544, MaxDD: 10.695, MAR: 0.0544 / 10.695, Calmar: 0.0018 };
      const expected = formatMetric("MAR", (0.0544 * 100) / 10.695);
      const { container } = render(<FullStatsTable metrics={legacy} />);
      expect(container.querySelector("[data-metric='MAR'] td:nth-child(2)")?.textContent).toBe(expected);
      expect(container.querySelector("[data-metric='Calmar'] td:nth-child(2)")?.textContent).toBe(expected);
      // idempotent
      const again = render(<FullStatsTable metrics={normalizeDisplayMetrics(legacy)} />);
      expect(again.container.querySelector("[data-metric='MAR'] td:nth-child(2)")?.textContent).toBe(expected);
    });
  });

  it("only renders metrics actually present (skips missing keys)", () => {
    render(<FullStatsTable metrics={{ Sharpe: 1.5, Trades: 10 }} />);
    expect(screen.getByText("Sharpe")).toBeTruthy();
    expect(screen.getByText("Trades")).toBeTruthy();
    expect(screen.queryByText("Ulcer Index")).toBeNull();
    expect(screen.queryByText("CAGR")).toBeNull();
  });

  it("renders a positive-infinity metric state as infinity", () => {
    const { container } = render(
      <FullStatsTable
        metrics={{ ProfitFactor: null } as unknown as Record<string, number>}
        metricStates={{ ProfitFactor: { status: "positive_infinity" } }}
      />,
    );
    const cell = container.querySelector("[data-metric='ProfitFactor'] td:nth-child(2)");
    expect(cell?.textContent).toBe("∞");
  });

  it("renders an empty state when there are no metrics", () => {
    render(<FullStatsTable metrics={null} />);
    expect(screen.getByText(/No metrics/)).toBeTruthy();
  });

  // X9: each metric row carries a plain-English explanation as a tooltip + aria.
  it("attaches a metric explanation tooltip to each row (X9)", () => {
    const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
    const sharpeRow = container.querySelector("[data-metric='Sharpe']");
    expect(sharpeRow?.getAttribute("title")).toContain("risk-adjusted");
    expect(sharpeRow?.getAttribute("aria-label")).toContain("Sharpe");
  });

  // The UI renders backend-owned benchmark values without recalculating them.
  describe("benchmark comparison (X18)", () => {
    const backendBenchmark: BenchmarkMetrics = {
      status: "available",
      benchmark_id: "fixture:SPY",
      benchmark_label: "Benchmark (SPY)",
      periods_per_year: 365,
      return_basis: "adjusted_price_return",
      alignment_basis: "common_completed_reporting_sessions",
      interval: { start: "2025-01-01", end: "2025-12-31", observations: 365 },
      strategy: {
        TotalReturnPct: 12,
        CAGR: 0.123,
        MaxDD: 5.5,
        Volatility: 14,
        Sharpe: 1.25,
      },
      benchmark: {
        TotalReturnPct: 20,
        CAGR: 0.365,
        MaxDD: 7.25,
        Volatility: 18.5,
        Sharpe: 1.75,
      },
    };

    it("renders a benchmark column header naming the benchmark curve", () => {
      render(<FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={backendBenchmark} />);
      const table = screen.getByTestId("full-stats-table");
      // One header per group section that has rows (Return / Risk / Trade).
      expect(within(table).getAllByText(/Benchmark \(SPY\)/).length).toBeGreaterThan(0);
    });

    it("fills the benchmark cell for derivable metrics (CAGR, MaxDD, Sharpe)", () => {
      const { container } = render(
        <FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={backendBenchmark} />,
      );
      const cagrCell = container.querySelector("[data-metric='CAGR'] [data-testid='bench-cell']");
      expect(cagrCell).toBeTruthy();
      expect(cagrCell?.textContent).toBe("36.50%");
      const strategyCagr = container.querySelector(
        "[data-metric='CAGR'] td:nth-child(2)",
      );
      expect(strategyCagr?.textContent).toBe("12.30%");
      const sharpeCell = container.querySelector("[data-metric='Sharpe'] [data-testid='bench-cell']");
      expect(sharpeCell?.textContent).not.toBe("");
    });

    it("leaves a dash in the benchmark cell for non-derivable metrics", () => {
      const { container } = render(
        <FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={backendBenchmark} />,
      );
      // Expectancy is a per-trade metric — no benchmark-curve equivalent.
      const cell = container.querySelector("[data-metric='Expectancy'] [data-testid='bench-cell']");
      expect(cell?.textContent).toBe("—");
    });

    it("does not render a benchmark column when comparison is unavailable", () => {
      const unavailable = {
        ...backendBenchmark,
        status: "unavailable" as const,
        diagnostic: "missing intraday session metadata",
      };
      const { container } = render(
        <FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={unavailable} />,
      );
      expect(container.querySelector("[data-testid='bench-cell']")).toBeNull();
      expect(screen.getByTestId("benchmark-unavailable").textContent).toContain(
        "missing intraday session metadata",
      );
    });

    it("says better or worse by the saved run's own aligned value", () => {
      const { container } = render(<FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={backendBenchmark} />);
      const word = (key: string) => container.querySelector(`[data-metric='${key}'] [data-testid='bench-word']`)?.textContent;
      expect(word("CAGR")).toBe("worse");
      // 5.50 (aligned) against 7.25; the run's own 10.70 would be worse.
      expect(word("MaxDD")).toBe("better");
      expect(word("Expectancy")).toBe("");
    });

    it("a missing or non-finite benchmark value is a dash without a word", () => {
      const picked: BenchmarkMetrics = {
        status: "available", benchmark_id: "SPY", benchmark_label: "Benchmark: SPY",
        benchmark: { NetProfit: 20000, Sortino: 1.5, MAR: null, CAGR: NaN },
      };
      const { container } = render(<FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={picked} />);
      const row = (key: string) => [...container.querySelectorAll(`[data-metric='${key}'] td`)].slice(2).map((td) => td.textContent);
      expect(row("NetProfit")).toEqual(["20,000", "better"]);
      expect(row("Sortino")).toEqual(["1.50", "worse"]);
      for (const key of ["MAR", "CAGR", "Sharpe"]) expect(row(key)).toEqual(["—", ""]);
    });

    it("does not render a benchmark column when no payload is passed", () => {
      const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
      expect(container.querySelector("[data-testid='bench-cell']")).toBeNull();
    });
  });
});
