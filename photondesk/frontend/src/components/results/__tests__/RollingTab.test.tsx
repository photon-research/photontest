import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import RollingTab from "../RollingTab";
import { resolveWindow } from "@/utils/resultPeriod";
import { dailyCloses, rollingEquityStats } from "@/utils/rolling";
import type { EquitySeries, TradeRecord } from "@/types/run";

const dates = Array.from({ length: 800 }, (_, i) => new Date(Date.UTC(2020, 0, 1 + i)).toISOString().slice(0, 10));
const SERIES: EquitySeries = { dates, curves: { Combined: dates.map((_, i) => 100000 * (1 + 0.0004 * i + 0.01 * Math.sin(i / 9))) } };
const TRADES = Array.from({ length: 150 }, (_, k) => ({
  symbol: "SPY", side: "long", entry_date: k * 5, exit_date: k * 5 + 2, entry_date_idx: k * 5, exit_date_idx: k * 5 + 2,
  entry_price: 100, exit_price: 101, quantity: 10, pnl: k % 3 === 0 ? -5 : 8, pnl_pct: 0, bars_held: 2,
})) as TradeRecord[];

const traces = (testId: string) =>
  JSON.parse(within(screen.getByTestId(testId)).getByTestId("plotly-chart").getAttribute("data-traces")!) as { name: string; x: string[]; y: (number | null)[] }[];

describe("RollingTab", () => {
  it("draws 3/6/12-month equity windows and 20/50/100-trade windows", () => {
    render(<RollingTab equitySeries={SERIES} trades={TRADES} />);
    for (const id of ["rolling-drawdown", "rolling-sharpe", "rolling-cagr"]) {
      expect(traces(id).map((t) => t.name)).toEqual(["3 months", "6 months", "12 months"]);
    }
    for (const id of ["rolling-expectancy", "rolling-pf", "rolling-winrate"]) {
      expect(traces(id).map((t) => t.name)).toEqual(["last 20 trades", "last 50 trades", "last 100 trades"]);
    }
    // Every window of 3 trades has one loser here: win rate 2/3 over 20... the
    // exact share depends on the window; the first 20-trade window holds 7 losers.
    expect(traces("rolling-winrate")[0].y[0]).toBeCloseTo((13 / 20) * 100, 9);
  });

  it("shows the period's dates of values computed over the whole run", () => {
    const win = resolveWindow({ kind: "custom", start: "2021-06-01", end: "2021-12-31" }, SERIES)!;
    render(<RollingTab equitySeries={SERIES} trades={TRADES} window={win} />);
    const sharpe = traces("rolling-sharpe")[2];
    expect(sharpe.x[0]).toBe("2021-06-01");
    expect(sharpe.x.at(-1)).toBe("2021-12-31");
    const full = rollingEquityStats(dailyCloses(SERIES.dates, SERIES.curves.Combined), 12, 252);
    const k = full.days.indexOf("2021-06-01");
    expect(sharpe.y[0]).toBeCloseTo(full.sharpe[k]!, 12);
  });

  it("says when a run has no trades", () => {
    render(<RollingTab equitySeries={SERIES} trades={[]} />);
    expect(screen.getByText("No closed trades")).toBeTruthy();
  });
});
