import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import KeyMetricDeltas from "../KeyMetricDeltas";
import type { RunDiff } from "@/api/runs";

// X26 — iteration-feedback headline. Given the run-diff (X16 data), compose the
// X9 delta helpers into the signature "Sharpe 0.87 → 1.05" feedback line.
function diffWith(metrics: RunDiff["metrics_diff"]): RunDiff {
  return {
    run_a_id: "prev",
    run_b_id: "curr",
    run_a_number: 1,
    run_b_number: 2,
    metrics_diff: metrics,
    config_diff: [],
  };
}

describe("KeyMetricDeltas", () => {
  it("renders the signature previous→current line for a key metric", () => {
    render(
      <KeyMetricDeltas
        diff={diffWith({ Sharpe: { run_a: 0.87, run_b: 1.05, delta: 0.18 } })}
      />,
    );
    const row = screen.getByTestId("key-metric-Sharpe");
    expect(row.textContent).toContain("Sharpe");
    // previous → current, formatted with the central metricFormat (2 decimals).
    expect(row.textContent).toContain("0.87");
    expect(row.textContent).toContain("1.05");
    // signed, polarity-aware delta text.
    expect(row.textContent).toContain("+0.18");
  });

  it("colors an improvement green and a regression red (polarity-aware)", () => {
    render(
      <KeyMetricDeltas
        diff={diffWith({
          Sharpe: { run_a: 0.87, run_b: 1.05, delta: 0.18 }, // higher-is-better, up = better
          MaxDD: { run_a: 10, run_b: 20, delta: 10 }, // lower-is-better, up = worse
        })}
      />,
    );
    const better = screen.getByTestId("key-metric-Sharpe").querySelector("[data-delta]");
    const worse = screen.getByTestId("key-metric-MaxDD").querySelector("[data-delta]");
    expect(better?.getAttribute("data-improved")).toBe("true");
    expect(worse?.getAttribute("data-improved")).toBe("false");
  });

  it("shows the engine Calmar on both sides (B6)", () => {
    render(
      <KeyMetricDeltas
        diff={diffWith({
          CAGR: { run_a: 0.1, run_b: 0.2, delta: 0.1 },
          MaxDD: { run_a: 10, run_b: 10, delta: 0 },
          Calmar: { run_a: 1.25, run_b: 2.5, delta: 1.25 },
        })}
      />,
    );
    const row = screen.getByTestId("key-metric-Calmar");
    expect(row.textContent).toContain("1.25");
    expect(row.textContent).toContain("2.50");
  });

  it("omits a metric whose value did not change between runs", () => {
    render(
      <KeyMetricDeltas
        diff={diffWith({ Sharpe: { run_a: 1.0, run_b: 1.0, delta: 0 } })}
      />,
    );
    expect(screen.queryByTestId("key-metric-Sharpe")).toBeNull();
  });

  it("renders nothing when no key metric changed", () => {
    const { container } = render(
      <KeyMetricDeltas
        diff={diffWith({ Sharpe: { run_a: 1.0, run_b: 1.0, delta: 0 } })}
      />,
    );
    expect(container.querySelector("[data-testid='key-metric-deltas']")).toBeNull();
  });

  it("renders nothing when the diff is null", () => {
    const { container } = render(<KeyMetricDeltas diff={null} />);
    expect(container.firstChild).toBeNull();
  });
});
