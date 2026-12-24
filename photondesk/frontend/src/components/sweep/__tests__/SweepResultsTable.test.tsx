import { describe, it, expect, vi, beforeAll, afterAll } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import SweepResultsTable from "../SweepResultsTable";
import type { SweepRunResult } from "@/types/sweep";
import { gradientBg } from "@/utils/gradient";

// happy-dom reports 0x0 layout; stub offsetHeight so the virtualizer has a real
// viewport (rows 24px, container 500px) — same approach as TradesTab tests.
let _restore: (() => void) | undefined;
beforeAll(() => {
  const desc = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetHeight");
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get(this: HTMLElement) {
      return this.tagName === "TR" ? 24 : 500;
    },
  });
  _restore = () => {
    if (desc) Object.defineProperty(HTMLElement.prototype, "offsetHeight", desc);
    else delete (HTMLElement.prototype as unknown as Record<string, unknown>).offsetHeight;
  };
});
afterAll(() => _restore?.());

function dataRowCount(container: HTMLElement): number {
  return container.querySelectorAll('tbody tr:not([aria-hidden="true"])').length;
}

function makeRuns(n: number): SweepRunResult[] {
  return Array.from({ length: n }, (_, i) => ({
    run_id: `run-${i}`,
    run_number: i + 1,
    status: "completed",
    params: { "strategies.0.fast": i },
    metrics: { CAGR: 0.1 + i * 0.001, Sharpe: 1 + i * 0.01, MaxDD: -0.2, Trades: 50, PctWins: 55, ProfitFactor: 1.5 },
    duration_ms: 1000,
  })) as unknown as SweepRunResult[];
}

const PARAM_PATHS = ["strategies.0.fast"];

describe("SweepResultsTable virtualization", () => {
  it("renders a bounded window of rows for a large result set (< 200 DOM rows)", () => {
    const runs = makeRuns(2000);
    const { container } = render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    const rendered = dataRowCount(container);
    expect(rendered).toBeGreaterThan(0);
    expect(rendered).toBeLessThan(200);
  });

  it("renders all rows when the set is small", () => {
    const runs = makeRuns(5);
    const { container } = render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    expect(dataRowCount(container)).toBe(5);
  });

  it("fires onRowClick with the run id of a rendered row", () => {
    const onRowClick = vi.fn();
    const runs = makeRuns(5);
    render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()} onRowClick={onRowClick}
      />,
    );
    // Sorted by Sharpe desc -> run-4 (highest Sharpe) is first.
    fireEvent.click(screen.getByText("1.04")); // Sharpe of run-4 = 1 + 4*0.01
    expect(onRowClick).toHaveBeenCalledWith("run-4");
  });

  // --- X11: j/k/Enter keyboard navigation ---

  it("j/k move the active row and Enter opens it", () => {
    const onRowClick = vi.fn();
    const runs = makeRuns(5);
    const { container } = render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()} onRowClick={onRowClick}
      />,
    );
    const grid = container.querySelector('[role="grid"]') as HTMLElement;
    expect(grid).toBeTruthy();
    grid.focus();

    // Sorted by Sharpe desc -> run-4, run-3, run-2, run-1, run-0.
    // Enter on the default active row (0) opens run-4.
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onRowClick).toHaveBeenLastCalledWith("run-4");

    // j -> down to run-3, Enter opens it.
    fireEvent.keyDown(grid, { key: "j" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onRowClick).toHaveBeenLastCalledWith("run-3");

    // k -> back up to run-4.
    fireEvent.keyDown(grid, { key: "k" });
    fireEvent.keyDown(grid, { key: "Enter" });
    expect(onRowClick).toHaveBeenLastCalledWith("run-4");
  });

  it("marks the active row with aria-selected for the keyboard cursor", () => {
    const runs = makeRuns(5);
    const { container } = render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()} onRowClick={vi.fn()}
      />,
    );
    const grid = container.querySelector('[role="grid"]') as HTMLElement;
    grid.focus();
    fireEvent.keyDown(grid, { key: "j" });
    const active = container.querySelector('tbody tr[aria-selected="true"]');
    expect(active).toBeTruthy();
  });
});

describe("SweepResultsTable shared formatters (L8)", () => {
  // Realistic engine units per the metric-units contract: MaxDD is ALREADY a
  // percent, PctWins is a DECIMAL fraction, CAGR is a decimal fraction.
  function contractRuns(): SweepRunResult[] {
    return [
      {
        run_id: "a", run_number: 1, status: "completed",
        params: { "strategies.0.fast": 5 },
        metrics: { CAGR: 0.12, Sharpe: 1.5, MaxDD: 20.05, Trades: 114, PctWins: 0.78, ProfitFactor: 1.38 },
        duration_ms: 1200,
      },
      {
        run_id: "b", run_number: 2, status: "completed",
        params: { "strategies.0.fast": 10 },
        metrics: { CAGR: 0.05, Sharpe: 0.8, MaxDD: 35.0, Trades: 60, PctWins: 0.55, ProfitFactor: 1.1 },
        duration_ms: 1300,
      },
    ] as unknown as SweepRunResult[];
  }

  it("formats MaxDD as an already-percent value (NOT ×100) via the shared registry", () => {
    render(
      <SweepResultsTable
        runs={contractRuns()} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    // keyPctRaw: 20.05 -> "20.1%", NOT the old (20.05*100) = "2005.00%".
    expect(screen.getByText("20.1%")).toBeTruthy();
    expect(screen.queryByText("2005.00%")).toBeNull();
  });

  it("formats PctWins as a fraction ×100 via the shared registry", () => {
    render(
      <SweepResultsTable
        runs={contractRuns()} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    // keyPctFromFraction: 0.78 -> "78.0%", NOT the old 0.78.toFixed(1) = "0.8".
    expect(screen.getByText("78.0%")).toBeTruthy();
  });

  it("shades the best MaxDD (lowest, since lower is better) green and the worst red", () => {
    render(
      <SweepResultsTable
        runs={contractRuns()} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    // Polarity gradient like the workbench: best = hue 145 (green), worst = hue 0 (red).
    const best = screen.getByText("20.1%");
    const worst = screen.getByText("35.0%");
    expect(best.getAttribute("style")).toContain(`background-color: ${gradientBg(1)}`);
    expect(worst.getAttribute("style")).toContain(`background-color: ${gradientBg(0)}`);
    // Trades is neutral: no gradient.
    expect(screen.getByText("114").getAttribute("style")).toBeNull();
  });

  it("uses the registry labels and sorts through the parent", () => {
    const onSortChange = vi.fn();
    render(
      <SweepResultsTable
        runs={contractRuns()} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={onSortChange}
      />,
    );
    const headers = screen.getAllByRole("columnheader").map((h) => h.textContent);
    expect(headers).toEqual(["#", "fast", "Per year", "Sharpe", "Worst fall", "Trades", "Winners", "Profit factor", "Duration"]);
    expect(screen.getByRole("columnheader", { name: "Sharpe" }).getAttribute("aria-sort")).toBe("descending");
    fireEvent.click(screen.getByRole("columnheader", { name: "Worst fall" }));
    expect(onSortChange).toHaveBeenCalledWith("MaxDD");
  });

  it("shows a dash for a missing metric", () => {
    const runs = contractRuns();
    delete (runs[1].metrics as Record<string, number>).Sharpe;
    render(
      <SweepResultsTable
        runs={runs} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()}
      />,
    );
    expect(screen.getByText("—")).toBeTruthy();
  });

  it("toggles selection without opening the run", () => {
    const onRowClick = vi.fn();
    const onToggleSelect = vi.fn();
    render(
      <SweepResultsTable
        runs={contractRuns()} paramPaths={PARAM_PATHS} sortBy="Sharpe" sortAscending={false}
        onSortChange={vi.fn()} onRowClick={onRowClick} selectedRunIds={new Set()} onToggleSelect={onToggleSelect}
      />,
    );
    fireEvent.click(screen.getByLabelText("Select run 1"));
    expect(onToggleSelect).toHaveBeenCalledWith("a");
    expect(onRowClick).not.toHaveBeenCalled();
  });
});
