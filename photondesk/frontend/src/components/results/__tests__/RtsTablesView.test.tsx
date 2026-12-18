import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({
  default: () => function MockPlot(props: { data: unknown[] }) {
    return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
  },
}));
vi.mock("plotly.js-cartesian-dist-min", () => ({ default: {} }));
import RtsTablesView from "../RtsTablesView";
import type { RunResult } from "@/types/run";

function run(rts: RunResult["rts"]): RunResult {
  return {
    id: "r1", session_id: "s1", run_number: 1, status: "completed", error_message: null,
    metrics: {}, equity_series: null, trades: [], duration_ms: 1, created_at: "t", logs: [],
    kind: rts?.kind ?? null, rts,
  };
}

describe("RtsTablesView", () => {
  it("shows the table in executor order with nulls blank, and the run's files as downloads", () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_scan",
          tables: { scan: { columns: ["Date", "Symbol", "Value"], rows: [["2025-01-09", "BBB", 3], ["2025-01-08", "AAA", null]] } },
          files: [{ name: "out/scan.csv", size: 2048 }],
          warnings: ["late data"],
        })}
      />,
    );
    const grid = screen.getByRole("grid", { name: "Scan results" });
    const headers = within(grid).getAllByRole("columnheader").map((h) => h.textContent);
    expect(headers).toEqual(["Date", "Symbol", "Value"]);
    const rows = within(grid).getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell").map((c) => c.textContent));
    expect(rows[0]).toEqual(["2025-01-09", "BBB", "3"]);
    expect(rows[1][0]).toBe("2025-01-08");
    expect(rows[1][2]).not.toBe("null");
    const link = screen.getByRole("link", { name: /out\/scan\.csv/ });
    expect(link.getAttribute("href")).toBe("/api/sessions/s1/runs/r1/files/out/scan.csv");
    expect(link.getAttribute("download")).toBe("scan.csv");
    expect(screen.getByText("2.0 KB")).toBeTruthy();
    expect(screen.getByText("late data")).toBeTruthy();
  });

  it("shows the order list inline above the order table, and paths written outside the run", () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_orders",
          tables: { orders: { columns: ["act", "qty", "sym"], rows: [["BUY", 100, "AAA"]] } },
          files: [],
          warnings: [],
          orders_text: "*** ORDERS TO PLACE BEFORE THE OPEN OF 1/13/25 ***\n\nHold entry orders\n",
          external_paths: ["/srv/orders/today.txt"],
        })}
      />,
    );
    const text = screen.getByTestId("rts-orders-text");
    expect(text.textContent).toContain("*** ORDERS TO PLACE BEFORE THE OPEN OF 1/13/25 ***");
    const grid = screen.getByRole("grid", { name: "Tomorrow's orders" });
    expect(text.compareDocumentPosition(grid) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(grid).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["act", "qty", "sym"]);
    expect(screen.getByTestId("rts-external-paths").textContent).toContain("/srv/orders/today.txt");
  });

  it("a Test shows its Results row, the authored Graphs and the stats history on demand", async () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_test",
          tables: {
            testlist: { columns: ["Test", "Name", "Last"], rows: [["0001", "demo", 10105]] },
            stats: {
              columns: ["Date", "Strategy", "Eq", "Equity", "Drawdown", "Daily"],
              rows: [
                ["1/6/25", "Hold", 2500, 2500, 0, 0], ["1/6/25", "Combined", 10000, 10000, 0, 0],
                ["1/7/25", "Hold", 2510, 2510, 0, 0.004], ["1/7/25", "Combined", 10010, 10010, 0, 0.001],
              ],
            },
          },
          files: [],
          warnings: [],
        })}
      />,
    );
    expect(screen.getByRole("grid", { name: "Test results" })).toBeTruthy();
    const chart = await screen.findByTestId("plotly-chart");
    const traces = JSON.parse(chart.getAttribute("data-traces")!);
    expect(traces.map((t: { name: string }) => t.name)).toEqual(["Hold", "Combined"]);
    expect(traces[1].x).toEqual(["2025-01-06", "2025-01-07"]);
    expect(traces[1].y).toEqual([10000, 10010]);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(1);
    expect(screen.queryByRole("grid", { name: "Stats history" })).toBeNull();
    const history = screen.getByTestId("rts-stats-history") as HTMLDetailsElement;
    history.open = true;
    fireEvent(history, new Event("toggle"));
    expect(await screen.findByRole("grid", { name: "Stats history" })).toBeTruthy();
  });

  it("a Test with Learn items shows the Learn skill table below its Results row", () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_test",
          tables: {
            testlist: { columns: ["Test", "Name"], rows: [["0001", "demo"]] },
            learn: {
              columns: ["learn", "period", "metric", "dates", "value", "se", "baselines", "pinned"],
              rows: [
                ["Pred", "all", "rank_corr", 153, 0.248, 0.031, "best single feature 0.1 (model 0.2 on the same rows)", "Learn(target = FwdRet(5), features = [IBS], model = ridge)"],
                ["Pred", "2023", "rank_corr", 0, null, null, null, null],
              ],
            },
          },
          files: [],
          warnings: [],
        })}
      />,
    );
    const grid = screen.getByRole("grid", { name: "Learn skill" });
    const results = screen.getByRole("grid", { name: "Test results" });
    expect(results.compareDocumentPosition(grid) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const rows = within(grid).getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell").map((c) => c.textContent));
    expect(rows[0].slice(0, 5)).toEqual(["Pred", "all", "rank_corr", "153", "0.248"]);
    expect(rows[1].slice(4)).toEqual(["", "", "", ""]);
  });

  const NUMBERS = [123456.789123, 1000, 12.3456789, -0.00012345678, 0.5, 20250109];

  it("rounds long decimals on screen and keeps the full value on hover", () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_scan",
          tables: { scan: { columns: ["Value", "Text"], rows: [...NUMBERS.map((n) => [n, "x"]), [null, "0001.23456789"], [null, "2025-01-09"]] } },
          files: [],
          warnings: [],
        })}
      />,
    );
    const cells = within(screen.getByRole("grid", { name: "Scan results" })).getAllByRole("cell").map((c) => c.textContent);
    expect(cells.filter((_, i) => i % 2 === 0)).toEqual(["123456.79", "1000", "12.3457", "-0.000123", "0.5", "20250109", "", ""]);
    expect(cells.slice(-3)).toEqual(["0001.23456789", "", "2025-01-09"]);
    expect(screen.getByText("12.3457").getAttribute("title")).toBe("12.3456789");
    expect(screen.getByText("-0.000123").getAttribute("title")).toBe("-0.00012345678");
    expect(screen.getByText("0.5").getAttribute("title")).toBeNull();
  });

  it("an Orders run keeps every digit", () => {
    render(
      <RtsTablesView
        sessionId="s1"
        run={run({
          kind: "rts_orders",
          tables: { orders: { columns: ["Price"], rows: NUMBERS.map((n) => [n]) } },
          files: [],
          warnings: [],
        })}
      />,
    );
    const cells = within(screen.getByRole("grid", { name: "Tomorrow's orders" })).getAllByRole("cell").map((c) => c.textContent);
    expect(cells).toEqual(NUMBERS.map(String));
  });

  it("renders nothing for a run without RTS output", () => {
    const { container } = render(<RtsTablesView sessionId="s1" run={run(null)} />);
    expect(container.innerHTML).toBe("");
  });

  it("names an Optimize/Scan/Orders run in the address bar, but leaves a Test to its results panel (G5)", () => {
    window.history.replaceState(null, "", "/?session=s1&run=old&tab=trades");
    const scan = { kind: "rts_scan" as const, tables: {}, files: [], warnings: [] };
    const { unmount } = render(<RtsTablesView sessionId="s1" run={{ ...run(scan), id: "r9" }} />);
    expect(window.location.search).toBe("?session=s1&run=r9");
    unmount();
    render(<RtsTablesView sessionId="s1" run={run({ ...scan, kind: "rts_test" })} />);
    expect(window.location.search).toBe("?session=s1&run=r9");
  });
});
