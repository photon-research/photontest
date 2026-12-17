import { describe, it, expect, vi, beforeAll, afterAll } from "vitest";
import { render, screen } from "@testing-library/react";

// SweepResultsTab now embeds a Plotly sensitivity chart; Plotly needs real DOM
// APIs unavailable in happy-dom, so stub the factory + dist.
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: { data: unknown[] }) {
      return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));
vi.mock("@/utils/csv", () => ({ downloadCsv: vi.fn() }));

// SweepResultsTable is row-virtualized; happy-dom reports 0x0 layout, so stub
// offsetHeight to give the virtualizer a real viewport (rows 24px, container
// 500px) — otherwise no rows render.
let _restoreOffsetHeight: (() => void) | undefined;
beforeAll(() => {
  const desc = Object.getOwnPropertyDescriptor(HTMLElement.prototype, "offsetHeight");
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get(this: HTMLElement) {
      return this.tagName === "TR" ? 24 : 500;
    },
  });
  _restoreOffsetHeight = () => {
    if (desc) Object.defineProperty(HTMLElement.prototype, "offsetHeight", desc);
    else delete (HTMLElement.prototype as unknown as Record<string, unknown>).offsetHeight;
  };
});
afterAll(() => _restoreOffsetHeight?.());

const MOCK_DETAIL = {
  sweep: {
    id: "sw1", session_id: "s1", status: "completed" as const,
    sweep_spec: { params: [{ path: "strategies.0.max_positions", values: [3, 5, 10] }], sort_by: "Sharpe" },
    total_runs: 3, completed_runs: 3, failed_runs: 0,
    best_run_id: "r2", created_at: "2026-01-01", updated_at: "2026-01-01",
  },
  runs: [
    { run_id: "r2", run_number: 2, status: "completed", params: { "strategies.0.max_positions": 5 }, metrics: { Sharpe: 1.8, CAGR: 0.15, MaxDD: -0.10, Trades: 50, PctWins: 60, ProfitFactor: 2.0 }, duration_ms: 1100 },
    { run_id: "r1", run_number: 1, status: "completed", params: { "strategies.0.max_positions": 3 }, metrics: { Sharpe: 1.5, CAGR: 0.12, MaxDD: -0.15, Trades: 42, PctWins: 58, ProfitFactor: 1.8 }, duration_ms: 1200 },
    { run_id: "r3", run_number: 3, status: "completed", params: { "strategies.0.max_positions": 10 }, metrics: { Sharpe: 1.2, CAGR: 0.08, MaxDD: -0.20, Trades: 30, PctWins: 55, ProfitFactor: 1.5 }, duration_ms: 1300 },
  ],
};

// A second sweep optimized for a NON-default objective (CAGR) to prove the
// results table seeds its sort from the sweep's objective, not a hardwired one.
const MOCK_DETAIL_CAGR = {
  ...MOCK_DETAIL,
  sweep: {
    ...MOCK_DETAIL.sweep,
    id: "sw2",
    sweep_spec: { params: [{ path: "strategies.0.max_positions", values: [3, 5, 10] }], sort_by: "CAGR", sort_ascending: false },
  },
};

vi.mock("@/stores/sweepStore", () => ({
  useSweepStore: vi.fn((selector) => {
    const state = {
      sweepDetails: { sw1: MOCK_DETAIL, sw2: MOCK_DETAIL_CAGR },
      fetchSweepDetail: vi.fn(),
    };
    return typeof selector === "function" ? selector(state) : state;
  }),
}));

import SweepResultsTab from "../SweepResultsTab";
import { downloadCsv } from "@/utils/csv";
import { fireEvent, waitFor } from "@testing-library/react";

describe("SweepResultsTab", () => {
  it("renders sweep results header with status", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => {
      expect(screen.getAllByText(/completed/i).length).toBeGreaterThanOrEqual(1);
    });
  });

  it("renders results table with all runs", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => {
      expect(screen.getAllByText("1.80").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("1.50").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("1.20").length).toBeGreaterThanOrEqual(1);
    });
  });

  it("shows parameter column headers", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => {
      expect(screen.getByText("max_positions")).toBeTruthy();
    });
  });

  it("shows run count in header", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => {
      expect(screen.getByText(/3 of 3/)).toBeTruthy();
    });
  });

  it("calls onNavigateToRun with the run id when a row is clicked", async () => {
    const onNavigateToRun = vi.fn();
    render(
      <SweepResultsTab
        sessionId="s1"
        sweepId="sw1"
        onNavigateToRun={onNavigateToRun}
      />,
    );
    // Wait for the table to render.
    await waitFor(() => expect(screen.getAllByText("1.80").length).toBeGreaterThanOrEqual(1));
    // Rows are <tr> elements with onClick — click the first data row.
    const dataRows = screen.getAllByRole("row").filter((r) =>
      r.className.includes("cursor-pointer"),
    );
    expect(dataRows.length).toBeGreaterThan(0);
    fireEvent.click(dataRows[0]);
    expect(onNavigateToRun).toHaveBeenCalledTimes(1);
    // The first sorted run (by Sharpe desc) is r2.
    expect(onNavigateToRun).toHaveBeenCalledWith("r2");
  });

  it("seeds the table sort from the sweep's objective metric (CAGR)", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw2" />);
    await waitFor(() => {
      const select = screen.getByLabelText(/sort metric/i) as HTMLSelectElement;
      expect(select.value).toBe("CAGR");
    });
  });

  it("renders the objective-metric sensitivity chart (1-D line over the swept param)", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => expect(screen.getByTestId("plotly-chart")).toBeTruthy());
    const chart = screen.getByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces")!);
    // sort_by is "Sharpe"; single swept param -> a scatter (line) trace.
    expect(traces[0].type).toBe("scatter");
    // Sorted ascending by param value (3, 5, 10) -> Sharpe 1.5, 1.8, 1.2.
    expect(traces[0].y).toEqual([1.5, 1.8, 1.2]);
  });

  it("calls onOpenCompare with top-5 run ids when Compare Top N is clicked", async () => {
    const onOpenCompare = vi.fn();
    render(
      <SweepResultsTab
        sessionId="s1"
        sweepId="sw1"
        onOpenCompare={onOpenCompare}
      />,
    );
    await waitFor(() => expect(screen.getByText(/Compare Top/i)).toBeTruthy());
    fireEvent.click(screen.getByText(/Compare Top/i));
    expect(onOpenCompare).toHaveBeenCalledTimes(1);
    // Should pass at most 5 run ids (our mock has 3 runs).
    const [passedIds] = onOpenCompare.mock.calls[0] as [string[]];
    expect(passedIds.length).toBe(3);
    expect(passedIds).toContain("r2");
  });

  // --- X11: Compare-Top-N respects the table's checkbox selection ---

  it("Compare button compares the SELECTED runs (not top-5) when rows are checked", async () => {
    const onOpenCompare = vi.fn();
    render(
      <SweepResultsTab
        sessionId="s1"
        sweepId="sw1"
        onOpenCompare={onOpenCompare}
      />,
    );
    await waitFor(() => expect(screen.getAllByText("1.80").length).toBeGreaterThanOrEqual(1));

    // Check two specific rows (r1 and r3) via their row checkboxes.
    const checkboxes = screen.getAllByRole("checkbox");
    // Sorted by Sharpe desc -> rows are r2, r1, r3; check r1 (index 1) and r3 (index 2).
    fireEvent.click(checkboxes[1]);
    fireEvent.click(checkboxes[2]);

    // The action button now reflects the selection.
    const button = screen.getByText(/Compare Selected \(2\)/i);
    fireEvent.click(button);

    expect(onOpenCompare).toHaveBeenCalledTimes(1);
    const [passedIds] = onOpenCompare.mock.calls[0] as [string[]];
    expect(passedIds).toEqual(["r1", "r3"]);
  });

  it("Compare button passes selected ids in the table's sorted (display) order", async () => {
    const onOpenCompare = vi.fn();
    render(
      <SweepResultsTab
        sessionId="s1"
        sweepId="sw1"
        onOpenCompare={onOpenCompare}
      />,
    );
    await waitFor(() => expect(screen.getAllByText("1.80").length).toBeGreaterThanOrEqual(1));

    const checkboxes = screen.getAllByRole("checkbox");
    // Check r3 (index 2) first, then r2 (index 0) — selection order differs from display.
    fireEvent.click(checkboxes[2]);
    fireEvent.click(checkboxes[0]);

    fireEvent.click(screen.getByText(/Compare Selected \(2\)/i));
    const [passedIds] = onOpenCompare.mock.calls[0] as [string[]];
    // Display order is Sharpe desc -> r2 before r3, regardless of click order.
    expect(passedIds).toEqual(["r2", "r3"]);
  });

  it("falls back to Compare Top 5 label and top-5 ids when nothing is selected", async () => {
    const onOpenCompare = vi.fn();
    render(
      <SweepResultsTab
        sessionId="s1"
        sweepId="sw1"
        onOpenCompare={onOpenCompare}
      />,
    );
    await waitFor(() => expect(screen.getByText(/Compare Top 5/i)).toBeTruthy());
    fireEvent.click(screen.getByText(/Compare Top 5/i));
    const [passedIds] = onOpenCompare.mock.calls[0] as [string[]];
    // Top-5 in sorted (Sharpe desc) order, capped at the 3 available runs.
    expect(passedIds).toEqual(["r2", "r1", "r3"]);
  });

  it("exports the table's columns and text in the displayed order", async () => {
    render(<SweepResultsTab sessionId="s1" sweepId="sw1" />);
    await waitFor(() => expect(screen.getAllByText("1.80").length).toBeGreaterThanOrEqual(1));
    fireEvent.click(screen.getByRole("button", { name: "Export CSV" }));
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(filename).toBe("sweep-sw1.csv");
    expect(headers).toEqual(["#", "max_positions", "CAGR", "Sharpe", "MaxDD", "Trades", "PctWins", "ProfitFactor", "Duration"]);
    expect(rows.map((r) => r[1])).toEqual(["5", "3", "10"]);
    expect(rows[0][0]).toBe("1");
    expect(rows[0][3]).toBe("1.80");
  });
});
