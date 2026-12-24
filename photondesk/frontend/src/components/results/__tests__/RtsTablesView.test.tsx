import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({
  default: () => function MockPlot(props: { data: unknown[] }) {
    return <div data-testid="plotly-chart" data-traces={JSON.stringify(props.data)} />;
  },
}));
vi.mock("plotly.js-cartesian-dist-min", () => ({ default: {} }));
const getRunTable = vi.hoisted(() => vi.fn());
vi.mock("@/api/runs", async (original) => ({ ...(await original<typeof import("@/api/runs")>()), getRunTable }));
import RtsTablesView, { ScriptResults, StatsHistory } from "../RtsTablesView";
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

  it("says what an Optimize's percentages are of when that is not the account", () => {
    const table = { columns: ["rank", "annual_return_pct"], rows: [[1, 22.05]] };
    const rts = { kind: "rts_optimize" as const, tables: { trials: table, testlist: table }, files: [], warnings: [] };
    const { rerender } = render(<RtsTablesView run={run({ ...rts, optimize: { percentages: "of its allocation" } })} />);
    expect(screen.getAllByText(/percentages are of its allocation/)).toHaveLength(1);
    rerender(<RtsTablesView run={run({ ...rts, optimize: {} })} />);
    expect(screen.queryByText(/percentages are/)).toBeNull();
  });

  it("shows the order list inline above the order table, and paths written outside the run", () => {
    render(
      <RtsTablesView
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

  const STATS = {
    columns: ["Date", "Strategy", "Eq", "Equity", "Drawdown", "Daily"],
    rows: [
      ["1/6/25", "Hold", 2500, 2500, 0, 0], ["1/6/25", "Combined", 10000, 10000, 0, 0],
      ["1/7/25", "Hold", 2510, 2510, 0, 0.004], ["1/7/25", "Combined", 10010, 10010, 0, 0.001],
    ],
  };
  const DEFAULTS = ["Test", "Name", "Dates", "Periods", "NetProfit", "Comp", "ROR", "MaxDD", "MAR", "Trades", "PctWins", "Expectancy",
    "AvgWin", "AvgLoss", "WinLen", "LossLen", "ProfitFactor", "Sharpe", "AvgExp", "MaxExp"];
  const test = (tables: NonNullable<RunResult["rts"]>["tables"]) => run({ kind: "rts_test", tables, files: [], warnings: [] });

  it("a Test shows the script's own Results columns and Graphs", async () => {
    getRunTable.mockResolvedValue(STATS);
    render(<ScriptResults run={test({
      testlist: { columns: ["Test", "Name", "Last"], rows: [["0001", "demo", 10105]] }, stats: { ...STATS, rows: [], row_count: 4 } })} />);
    expect(screen.getByRole("grid", { name: "Test results" })).toBeTruthy();
    const traces = JSON.parse((await screen.findByTestId("plotly-chart")).getAttribute("data-traces")!);
    expect(traces.map((t: { name: string }) => t.name)).toEqual(["Hold", "Account"]);
    expect(traces[1].x).toEqual(["2025-01-06", "2025-01-07"]);
    expect(traces[1].y).toEqual([10000, 10010]);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(1);
  });

  it("a script without Results and Graphs shows neither and asks for no rows", () => {
    getRunTable.mockClear();
    const { container } = render(<ScriptResults run={test({ testlist: { columns: DEFAULTS, rows: [] },
      stats: { columns: ["Date", "Strategy", "Equity", "Drawdown", "Daily"], rows: [], row_count: 9 } })} />);
    expect(container.innerHTML).toBe("");
    expect(getRunTable).not.toHaveBeenCalled();
  });

  it("the stats history is fetched when it is opened", async () => {
    getRunTable.mockClear().mockResolvedValue(STATS);
    render(<StatsHistory run={test({ stats: { ...STATS, rows: [], row_count: 36764 } })} />);
    const history = screen.getByTestId("rts-stats-history") as HTMLDetailsElement;
    expect(history.textContent).toContain("36,764 rows");
    expect(getRunTable).not.toHaveBeenCalled();
    history.open = true;
    fireEvent(history, new Event("toggle"));
    expect(within(await screen.findByRole("grid", { name: "Stats history" })).getAllByRole("row")).toHaveLength(5);
    expect(getRunTable).toHaveBeenCalledExactlyOnceWith("s1", "r1", "stats");
  });

  it("a Test with Learn items shows the Learn skill table below its Results row", () => {
    render(<ScriptResults run={test({
      testlist: { columns: ["Test", "Name"], rows: [["0001", "demo"]] },
      learn: { columns: ["learn", "period", "value"], rows: [["Pred", "all", 0.248], ["Pred", "2023", null]] },
    })} />);
    const grid = screen.getByRole("grid", { name: "Learn skill" });
    expect(screen.getByRole("grid", { name: "Test results" }).compareDocumentPosition(grid) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const rows = within(grid).getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell").map((c) => c.textContent));
    expect(rows).toEqual([["Pred", "all", "0.248"], ["Pred", "2023", ""]]);
  });

  const NUMBERS = [123456.789123, 1000, 12.3456789, -0.00012345678, 0.5, 20250109];

  it("rounds long decimals on screen and keeps the full value on hover", () => {
    render(
      <RtsTablesView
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
    const { container } = render(<RtsTablesView run={run(null)} />);
    expect(container.innerHTML).toBe("");
  });

  it("names an Optimize, Scan or Orders run in the address bar (G5)", () => {
    window.history.replaceState(null, "", "/?session=s1&run=old&tab=trades");
    const scan = { kind: "rts_scan" as const, tables: {}, files: [], warnings: [] };
    render(<RtsTablesView run={{ ...run(scan), id: "r9" }} />);
    expect(window.location.search).toBe("?session=s1&run=r9");
  });
});
