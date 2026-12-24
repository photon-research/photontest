import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import RunDiffView from "../RunDiffView";

const mockDiff = {
  run_a_id: "r1",
  run_b_id: "r2",
  run_a_number: 1,
  run_b_number: 2,
  metrics_diff: {
    Sharpe: { run_a: 1.5, run_b: 1.8, delta: 0.3 },
    CAGR: { run_a: 0.12, run_b: 0.15, delta: 0.03 },
    // MaxDD is stored as a POSITIVE percent (canonical convention — see
    // the key numbers). 15% → 10% means the drawdown shrank.
    MaxDD: { run_a: 15, run_b: 10, delta: -5 },
  },
  config_diff: [
    { key: "strategies.0.entry_setup", run_a: "RSI(14) < 30", run_b: "RSI(7) < 25" },
  ],
};

function expandMetrics() {
  fireEvent.click(screen.getByText(/All Metrics/));
}

function metricRow(label: string): HTMLElement {
  // The metric label cell anchors the row; walk up to the <tr>.
  const cell = screen.getByText(label);
  const row = cell.closest("tr");
  if (!row) throw new Error(`no row for metric ${label}`);
  return row as HTMLElement;
}

describe("RunDiffView", () => {
  it("shows a loading state before diff data arrives", () => {
    render(<RunDiffView diff={null} loading />);
    expect(screen.getByText(/loading run differences/i)).toBeTruthy();
    expect(screen.getByTestId("run-diff-view").getAttribute("data-state")).toBe("loading");
  });

  it("shows a placeholder when no diff has been loaded yet", () => {
    render(<RunDiffView diff={null} />);
    expect(screen.getByText(/select two completed runs/i)).toBeTruthy();
    expect(screen.getByTestId("run-diff-view").getAttribute("data-state")).toBe("empty");
  });

  it("renders metrics table after expanding", () => {
    render(<RunDiffView diff={mockDiff} />);
    expect(screen.getByTestId("run-diff-view").getAttribute("data-state")).toBe("ready");
    expect(screen.queryByText("1.50")).toBeNull();
    expandMetrics();
    // Labels come from METRIC_META, not the raw key.
    expect(screen.getByText("Sharpe")).toBeTruthy();
    expect(screen.getByText("1.50")).toBeTruthy();
    expect(screen.getByText("1.80")).toBeTruthy();
  });

  it("renders config diff entries", () => {
    render(<RunDiffView diff={mockDiff} />);
    expect(screen.getByText(/entry_setup/)).toBeTruthy();
  });

  it("shows positive deltas with + sign after expanding metrics", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    expect(screen.getByText("+0.30")).toBeTruthy();
  });

  // --- X15: metric-aware formatting -----------------------------------------

  it("formats metric values in their display units (CAGR as a percent)", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    const row = metricRow("Per year");
    // 0.12 fraction → 12.0%, not the bare 0.12.
    expect(row.textContent).toContain("12.0%");
    expect(row.textContent).toContain("15.0%");
  });

  it("uses the human metric label, not the raw key", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    // MaxDD's label is "Worst fall".
    expect(screen.getByText("Worst fall")).toBeTruthy();
  });

  it("formats the delta in the metric's display units", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    const row = metricRow("Per year");
    // 0.03 fraction delta → +3.0%.
    expect(row.textContent).toContain("+3.0%");
  });

  // --- X15: polarity-aware coloring -----------------------------------------

  it("colors a higher-is-better improvement positive", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    const cell = metricRow("Sharpe").querySelector("[data-delta]");
    expect(cell?.getAttribute("data-improved")).toBe("true");
    expect(cell?.className).toContain("text-positive");
  });

  it("colors a shrinking drawdown (lower-is-better) positive", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    // MaxDD 15% → 10%: the drawdown SHRANK — an improvement for a lower-is-better
    // metric, painted green even though it is NOT a higher-is-better metric.
    const cell = metricRow("Worst fall").querySelector("[data-delta]");
    expect(cell?.getAttribute("data-improved")).toBe("true");
    expect(cell?.className).toContain("text-positive");
    expect(cell?.className).not.toContain("text-negative");
  });

  it("colors a deepening drawdown negative", () => {
    const worse = {
      ...mockDiff,
      metrics_diff: { MaxDD: { run_a: 10, run_b: 15, delta: 5 } },
    };
    render(<RunDiffView diff={worse} />);
    expandMetrics();
    const cell = metricRow("Worst fall").querySelector("[data-delta]");
    expect(cell?.getAttribute("data-improved")).toBe("false");
    expect(cell?.className).toContain("text-negative");
  });

  it("colors a neutral metric's delta muted (neither positive nor negative)", () => {
    const neutral = {
      ...mockDiff,
      metrics_diff: { Trades: { run_a: 40, run_b: 52, delta: 12 } },
    };
    render(<RunDiffView diff={neutral} />);
    expandMetrics();
    const cell = metricRow("Trades").querySelector("[data-delta]");
    expect(cell?.getAttribute("data-improved")).toBe("neutral");
    expect(cell?.className).not.toContain("text-positive");
    expect(cell?.className).not.toContain("text-negative");
  });

  it("does not use hardcoded tailwind green/red for metric deltas (themed tokens only)", () => {
    render(<RunDiffView diff={mockDiff} />);
    expandMetrics();
    for (const label of ["Sharpe", "Per year", "Worst fall"]) {
      const cell = metricRow(label).querySelector("[data-delta]");
      expect(cell?.className).not.toMatch(/text-(green|red)-/);
    }
  });

  it("shows config numbers as entered", () => {
    render(
      <RunDiffView
        diff={{
          ...mockDiff,
          config_diff: [{ key: "strategies[Momentum].max_positions", run_a: 5, run_b: 3 }],
        }}
      />
    );
    expect(screen.getByText("5")).toBeTruthy();
    expect(screen.getByText("3")).toBeTruthy();
    expect(screen.queryByText("5.00")).toBeNull();
  });

  it("orders All Metrics by the metric registry, unknown keys last (B14)", () => {
    const diff = {
      run_a_id: "a", run_b_id: "b", run_a_number: 1, run_b_number: 2, config_diff: [],
      metrics_diff: {
        ZZZ_custom: { run_a: 1, run_b: 2, delta: 1 },
        Trades: { run_a: 10, run_b: 12, delta: 2 },
        MaxDD: { run_a: 5, run_b: 4, delta: -1 },
        NetProfit: { run_a: 100, run_b: 120, delta: 20 },
      },
    };
    const { container } = render(<RunDiffView diff={diff} />);
    fireEvent.click(screen.getByText(/All Metrics/));
    const labels = [...container.querySelectorAll("tbody tr td:first-child")].map((td) => td.textContent);
    expect(labels).toEqual(["Net Profit", "Worst fall", "Trades", "ZZZ_custom"]);
  });

  it("renders empty state when no diffs", () => {
    render(
      <RunDiffView diff={{ ...mockDiff, metrics_diff: {}, config_diff: [] }} />
    );
    expect(screen.getByText(/identical/i)).toBeTruthy();
    expect(screen.getByTestId("run-diff-view").getAttribute("data-state")).toBe("identical");
  });

  it("tolerates missing diff payload fields", () => {
    render(
      <RunDiffView diff={{ ...mockDiff, metrics_diff: undefined, config_diff: undefined } as never} />
    );
    expect(screen.getByText(/identical|select two completed runs/i)).toBeTruthy();
  });

  it("falls back gracefully for unknown metric keys", () => {
    const unknown = {
      ...mockDiff,
      metrics_diff: { SomeNewMetric: { run_a: 1.234, run_b: 2.345, delta: 1.111 } },
    };
    render(<RunDiffView diff={unknown} />);
    expandMetrics();
    // Unknown key → raw key as label, num2 formatting, neutral delta.
    const row = metricRow("SomeNewMetric");
    expect(row.textContent).toContain("1.23");
    expect(row.textContent).toContain("2.35");
    const cell = row.querySelector("[data-delta]");
    expect(cell?.getAttribute("data-improved")).toBe("neutral");
  });
});
