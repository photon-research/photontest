import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import FullStatsTable from "../FullStatsTable";
import { KEY_NUMBERS } from "../StatCards";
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
  TotalReturnPct: 11,
  Volatility: 19,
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
    expect(screen.getByText("Worst point of a trade")).toBeTruthy();
    expect(screen.getByText("Best point of a trade")).toBeTruthy();
  });

  it("places each metric in its registry group", () => {
    const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
    const returnSection = container.querySelector('[data-group="Return"]')!;
    const riskSection = container.querySelector('[data-group="Risk"]')!;
    const tradeSection = container.querySelector('[data-group="Trade"]')!;
    expect(returnSection.querySelector('[data-metric="NetProfit"]')).toBeTruthy();
    expect(riskSection.querySelector('[data-metric="UlcerIndex"]')).toBeTruthy();
    expect(tradeSection.querySelector('[data-metric="TharpSQN"]')).toBeTruthy();
  });

  it("formats values through the central registry", () => {
    render(<FullStatsTable metrics={RICH_METRICS} />);
    expect(screen.getByText("0.70%")).toBeTruthy(); // Expectancy is a percent already
    expect(screen.getByText("38.72%")).toBeTruthy(); // so is AvgExposure
  });

  it("leaves out what the strip above shows, and a yearly return said twice", () => {
    const { container, rerender } = render(<FullStatsTable metrics={{ ...RICH_METRICS, ROR: 0.0544, "Final Equity": 1 }} />);
    for (const key of [...KEY_NUMBERS, "ROR"]) expect(container.querySelector(`[data-metric='${key}']`)).toBeNull();
    rerender(<FullStatsTable metrics={{ ...RICH_METRICS, ROR: 0.06 }} />);
    expect(container.querySelector("[data-metric='ROR'] td:nth-child(2)")?.textContent).toBe("6.0%");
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
    render(<FullStatsTable metrics={{ Sortino: 1.5, WinLen: 10 }} />);
    expect(screen.getByText("Sortino")).toBeTruthy();
    expect(screen.getByText("WinLen")).toBeTruthy();
    expect(screen.queryByText("Ulcer Index")).toBeNull();
    expect(screen.queryByText("MAR")).toBeNull();
  });

  it("renders a positive-infinity metric state as infinity", () => {
    const { container } = render(
      <FullStatsTable
        metrics={{ KRatio: null } as unknown as Record<string, number>}
        metricStates={{ KRatio: { status: "positive_infinity" } }}
      />,
    );
    const cell = container.querySelector("[data-metric='KRatio'] td:nth-child(2)");
    expect(cell?.textContent).toBe("∞");
  });

  it("renders an empty state when there are no metrics", () => {
    render(<FullStatsTable metrics={null} />);
    expect(screen.getByText(/No metrics/)).toBeTruthy();
  });

  // X9: each metric row carries a plain-English explanation as a tooltip + aria.
  it("attaches a metric explanation tooltip to each row (X9)", () => {
    const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
    const row = container.querySelector("[data-metric='Sortino']");
    expect(row?.getAttribute("title")).toContain("downside volatility");
    expect(row?.getAttribute("aria-label")).toContain("Sortino");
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

    it("fills the benchmark cell for derivable metrics (total return, volatility)", () => {
      const { container } = render(
        <FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={backendBenchmark} />,
      );
      const cells = (key: string) => [...container.querySelectorAll(`[data-metric='${key}'] td`)].map((td) => td.textContent).slice(1, 3);
      expect(cells("TotalReturnPct")).toEqual(["12.00%", "20.00%"]);
      expect(cells("Volatility")).toEqual(["14.00%", "18.50%"]);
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
      expect(word("TotalReturnPct")).toBe("worse");
      // 14 (aligned) against 18.5; the run's own 19 would be worse.
      expect(word("Volatility")).toBe("better");
      expect(word("Expectancy")).toBe("");
    });

    it("a missing or non-finite benchmark value is a dash without a word", () => {
      const picked: BenchmarkMetrics = {
        status: "available", benchmark_id: "SPY", benchmark_label: "Benchmark: SPY",
        benchmark: { NetProfit: 20000, Sortino: 1.5, MAR: null, Volatility: NaN },
        relative: { Correlation: 0.456 },
      };
      const { container } = render(<FullStatsTable metrics={RICH_METRICS} benchmarkMetrics={picked} />);
      const row = (key: string) => [...container.querySelectorAll(`[data-metric='${key}'] td`)].slice(2).map((td) => td.textContent);
      expect(row("NetProfit")).toEqual(["20,000", "better"]);
      expect(row("Sortino")).toEqual(["1.50", "worse"]);
      expect(screen.getByTestId("benchmark-correlation").textContent).toBe("Correlation with Benchmark: SPY: 0.46");
      for (const key of ["MAR", "Volatility", "TotalReturnPct"]) expect(row(key)).toEqual(["—", ""]);
    });

    it("does not render a benchmark column when no payload is passed", () => {
      const { container } = render(<FullStatsTable metrics={RICH_METRICS} />);
      expect(container.querySelector("[data-testid='bench-cell']")).toBeNull();
    });
  });
});
