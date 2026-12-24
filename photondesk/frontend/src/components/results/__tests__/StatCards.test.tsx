import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import StatCards, { KEY_NUMBERS } from "../StatCards";
import type { BenchmarkMetrics } from "@/types/run";

// Units mirror what the engine actually stores (verified against real runs):
//   CAGR     — decimal fraction (×100 on display)
//   MaxDD    — already a percent (no ×100)
//   PctWins  — decimal fraction win-rate (×100 on display)
//   Expectancy — already a percent per trade (no ×100)
const METRICS = {
  CAGR: 0.1234,
  Sharpe: 1.42,
  MaxDD: 8.1,
  PctWins: 0.63,
  ProfitFactor: 1.85,
  Trades: 142,
  Expectancy: 0.6952,
};

describe("StatCards", () => {
  it("shows the seven key numbers in order under their names, a dash for one the run lacks", () => {
    const { container } = render(<StatCards metrics={{ NetProfit: 1500, ...METRICS, MAR: 1.5, AvgExposure: 40 }} />);
    const cells = [...container.querySelectorAll("[data-kpi]")];
    expect(cells.map((n) => n.getAttribute("data-kpi"))).toEqual([...KEY_NUMBERS]);
    expect(cells.map((n) => n.textContent)).toEqual([
      "Per year12.3%", "Worst fall8.1%", "Sharpe1.42", "Profit factor1.85", "Trades142", "Winners63.0%", "Account—"]);
  });

  it("says what the account started from", () => {
    const { container } = render(<StatCards metrics={{ ...METRICS, "Initial Capital": 100000, "Final Equity": 112345.6 }} />);
    expect(container.querySelector("[data-kpi='Final Equity']")?.textContent).toBe("Account112,346from 100,000");
  });

  it("formats Sharpe as decimal", () => {
    render(<StatCards metrics={METRICS} />);
    expect(screen.getByText("1.42")).toBeTruthy();
  });

  it("formats Win % from the win-rate fraction", () => {
    render(<StatCards metrics={METRICS} />);
    expect(screen.getByText("63.0%")).toBeTruthy();
  });

  // §2.4.c — the canonical metric-units layer is decimal end-to-end: the backend
  // emits a win-rate as a DECIMAL FRACTION (0.62), and the frontend formats it
  // ONCE (×100 → "62.0%"). Assert there is no DOUBLE-correction (no re-×100 that
  // would render "6200%", nor a raw "0.62%").
  it("formats a canonical decimal win-rate once, with no double-correction (§2.4.c)", () => {
    render(<StatCards metrics={{ ...METRICS, PctWins: 0.62 }} />);
    expect(screen.getByText("62.0%")).toBeTruthy();
    expect(screen.queryByText("6200.0%")).toBeNull();
    expect(screen.queryByText("0.62%")).toBeNull();
  });

  it("renders a positive-infinity metric state as infinity, not zero", () => {
    const { container } = render(
      <StatCards
        metrics={{ ...METRICS, ProfitFactor: null } as unknown as Record<string, number>}
        metricStates={{ ProfitFactor: { status: "positive_infinity" } }}
      />,
    );
    const card = container.querySelector("[data-kpi='ProfitFactor']");
    expect(card?.textContent).toContain("∞");
    expect(card?.textContent).not.toContain("0.00");
  });

  it("renders an unavailable metric state as a dash, not zero", () => {
    const { container } = render(
      <StatCards
        metrics={{ ...METRICS, Sharpe: null } as unknown as Record<string, number>}
        metricStates={{ Sharpe: { status: "unavailable", reason: "non_finite" } }}
      />,
    );
    const card = container.querySelector("[data-kpi='Sharpe']");
    expect(card?.textContent).toContain("—");
    expect(card?.textContent).not.toContain("0.00");
  });

  // N10: coloring uses semantic status classes (text-positive/negative/warning)
  // that resolve to themed CSS vars (WCAG-AA on white), NOT the old literal
  // emerald/red/amber that failed contrast in light mode.
  it("applies the positive class for positive metrics (semantic, not literal emerald)", () => {
    const { container } = render(<StatCards metrics={METRICS} />);
    const cagrCard = container.querySelector("[data-kpi='CAGR']");
    expect(cagrCard?.querySelector(".text-positive")).toBeTruthy();
    expect(cagrCard?.querySelector(".text-emerald-400")).toBeNull();
  });

  it("renders null state when metrics is null", () => {
    render(<StatCards metrics={null} />);
    expect(screen.getByText("This run saved no numbers")).toBeTruthy();
  });

  // X9: each KPI card carries a plain-English explanation as a tooltip + aria.
  it("exposes a metric explanation tooltip on each card (X9)", () => {
    const { container } = render(<StatCards metrics={METRICS} />);
    const sharpeCard = container.querySelector("[data-kpi='Sharpe']");
    expect(sharpeCard?.getAttribute("title")).toContain("risk-adjusted");
    expect(sharpeCard?.getAttribute("aria-label")).toContain("Sharpe");
    expect(sharpeCard?.getAttribute("aria-label")).toContain("risk-adjusted");
  });

  // G2: each card's change vs the baseline run.
  const base = (metrics: Record<string, number>, extra: Record<string, unknown> = {}) => ({
    metrics, caption: "vs 12h ago", ...extra,
  });

  describe("changes vs the baseline (G2)", () => {
    it("shows no delta when there is no baseline", () => {
      const { container } = render(<StatCards metrics={METRICS} />);
      expect(container.querySelector("[data-kpi-delta]")).toBeNull();
    });

    it("shows a signed delta for a changed higher-is-better metric", () => {
      const { container } = render(
        <StatCards
          metrics={{ ...METRICS, Sharpe: 1.42 }}
          baseline={base({ ...METRICS, Sharpe: 1.2 })}
        />,
      );
      const card = container.querySelector("[data-kpi='Sharpe']");
      const delta = card?.querySelector("[data-kpi-delta]");
      expect(delta).toBeTruthy();
      expect(delta?.textContent).toContain("+0.22");
      // Improvement → positive class, not negative.
      expect(card?.querySelector("[data-kpi-delta].text-positive")).toBeTruthy();
    });

    it("colors a regression (lower Sharpe) negative", () => {
      const { container } = render(
        <StatCards
          metrics={{ ...METRICS, Sharpe: 1.0 }}
          baseline={base({ ...METRICS, Sharpe: 1.4 })}
        />,
      );
      const card = container.querySelector("[data-kpi='Sharpe']");
      expect(card?.querySelector("[data-kpi-delta].text-negative")).toBeTruthy();
    });

    it("treats a shrinking MaxDD as an improvement (lower-is-better)", () => {
      const { container } = render(
        <StatCards
          metrics={{ ...METRICS, MaxDD: 8 }}
          baseline={base({ ...METRICS, MaxDD: 12 })}
        />,
      );
      const card = container.querySelector("[data-kpi='MaxDD']");
      const delta = card?.querySelector("[data-kpi-delta]");
      expect(delta?.textContent).toContain("-4.0%");
      expect(card?.querySelector("[data-kpi-delta].text-positive")).toBeTruthy();
    });

    it("does not show a delta for an unchanged metric", () => {
      const { container } = render(
        <StatCards metrics={METRICS} baseline={base(METRICS)} />,
      );
      const card = container.querySelector("[data-kpi='Sharpe']");
      expect(card?.querySelector("[data-kpi-delta]")).toBeNull();
    });

    it("shows no change that would read as zero", () => {
      const { container } = render(<StatCards metrics={{ ...METRICS, CAGR: 0.12341 }} baseline={base({ ...METRICS, CAGR: 0.1234 })} />);
      expect(container.querySelector("[data-kpi-delta]")).toBeNull();
    });

    it("names the baseline in the delta tooltip", () => {
      const { container } = render(
        <StatCards metrics={{ ...METRICS, Sharpe: 1.5 }} baseline={base(METRICS, { title: "Compared with run #1" })} />,
      );
      const title = container.querySelector("[data-kpi='Sharpe'] [data-kpi-delta]")?.getAttribute("title");
      expect(title).toContain("vs 12h ago");
      expect(title).toContain("run #1");
    });

    it("never does arithmetic with an infinite PF: it names the baseline's value", () => {
      const inf = { ProfitFactor: { status: "positive_infinity" as const } };
      const { container, rerender } = render(
        <StatCards
          metrics={{ ...METRICS, ProfitFactor: null } as unknown as Record<string, number>}
          metricStates={inf}
          baseline={base(METRICS)}
        />,
      );
      const card = () => container.querySelector("[data-kpi='ProfitFactor']");
      expect(card()?.textContent).toContain("∞");
      expect(card()?.querySelector("[data-kpi-delta]")?.textContent).toBe("was 1.85");
      rerender(
        <StatCards
          metrics={METRICS}
          baseline={base({ ...METRICS, ProfitFactor: null } as unknown as Record<string, number>, { metricStates: inf })}
        />,
      );
      expect(card()?.querySelector("[data-kpi-delta]")?.textContent).toBe("was ∞");
      rerender(
        <StatCards
          metrics={{ ...METRICS, ProfitFactor: null } as unknown as Record<string, number>}
          metricStates={inf}
          baseline={base({ ...METRICS, ProfitFactor: null } as unknown as Record<string, number>, { metricStates: inf })}
        />,
      );
      expect(card()?.querySelector("[data-kpi-delta]")).toBeNull();
    });

    it("shows a finite PF (some losing trades) as a number with a numeric change", () => {
      const { container } = render(
        <StatCards metrics={{ ...METRICS, ProfitFactor: 2.35 }} baseline={base(METRICS)} />,
      );
      const card = container.querySelector("[data-kpi='ProfitFactor']");
      expect(card?.textContent).toContain("2.35");
      expect(card?.querySelector("[data-kpi-delta]")?.textContent).toBe("+0.50");
    });
  });

  describe("benchmark picked after the run", () => {
    const picked = (benchmark: BenchmarkMetrics["benchmark"]): BenchmarkMetrics => ({
      status: "available", benchmark_id: "SPY", benchmark_label: "Benchmark: SPY", benchmark,
    });
    const line = (c: HTMLElement, key: string) => c.querySelector(`[data-kpi='${key}'] [data-kpi-benchmark]`);

    it("shows its value below, next to the baseline change", () => {
      const { container } = render(
        <StatCards metrics={METRICS} baseline={base({ ...METRICS, CAGR: 0.1 })} benchmarkMetrics={picked({ CAGR: 0.102, MaxDD: 5, Sharpe: 1.42 })} />,
      );
      expect(line(container, "CAGR")?.textContent).toBe("SPY 10.2%");
      expect(line(container, "MaxDD")?.textContent).toBe("SPY 5.0%");
      expect(container.querySelector("[data-kpi='CAGR'] [data-kpi-delta]")?.textContent).toBe("+2.3%");
      // No counterpart: nothing about the benchmark.
      expect(line(container, "ProfitFactor")).toBeNull();
    });

    it("a missing value is a dash", () => {
      const { container } = render(<StatCards metrics={METRICS} benchmarkMetrics={picked({ CAGR: null })} />);
      expect(line(container, "CAGR")?.textContent).toBe("SPY —");
      expect(line(container, "Sharpe")?.textContent).toBe("SPY —");
    });

    it("shows nothing when there are no numbers", () => {
      const { container } = render(<StatCards metrics={METRICS} benchmarkMetrics={{ ...picked({ CAGR: 0.1 }), status: "unavailable" }} />);
      expect(container.querySelector("[data-kpi-benchmark]")).toBeNull();
    });
  });
});
