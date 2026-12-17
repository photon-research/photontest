import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import DrawdownStatsTable from "../DrawdownStatsTable";
import type { EquitySeries } from "@/types/run";

// A series with one clean recovered drawdown (100→80→recovers to 100) followed
// by a trailing decline that never recovers (110→66).
//   idx:    0    1   2   3    4    5   6
const DATES = [
  "2020-01-01",
  "2020-01-02",
  "2020-01-03",
  "2020-01-04",
  "2020-01-05",
  "2020-01-06",
  "2020-01-07",
];
const SERIES: EquitySeries = {
  dates: DATES,
  curves: { Combined: [100, 90, 80, 90, 100, 110, 66] },
};

describe("DrawdownStatsTable (X8)", () => {
  it("renders the summary worst-drawdown depth from the primary curve", () => {
    render(<DrawdownStatsTable equitySeries={SERIES} />);
    // Worst depth is the trailing 110→66 = -40%.
    expect(screen.getByTestId("dd-max-drawdown").textContent).toContain("-40.00%");
  });

  it("renders the longest-drawdown and max-time-to-recovery spans in bars", () => {
    render(<DrawdownStatsTable equitySeries={SERIES} />);
    // Longest underwater span = trailing unrecovered episode peak@5 → end@6 = 1 bar?
    // No: the recovered first episode peak@0 → recovery@4 = 4 bars is longer.
    expect(screen.getByTestId("dd-longest").textContent).toContain("4");
    // Max time-to-recovery only counts the recovered episode (4 bars).
    expect(screen.getByTestId("dd-time-to-recovery").textContent).toContain("4");
  });

  it("renders the time-in-drawdown share", () => {
    render(<DrawdownStatsTable equitySeries={SERIES} />);
    // Underwater bars: idx 1,2,3 (first episode) + idx 6 (trailing) = 4 of 7.
    const el = screen.getByTestId("dd-time-in-drawdown");
    expect(el.textContent).toContain("4");
    expect(el.textContent).toContain("57");
  });

  it("lists the worst episodes worst-first with depth and recovery dates", () => {
    render(<DrawdownStatsTable equitySeries={SERIES} />);
    const rows = screen
      .getByRole("grid", { name: "Worst drawdown episodes" })
      .querySelectorAll("tbody tr[data-row-key]");
    expect(rows.length).toBe(2);
    // Worst (deepest) episode first: the trailing -40% one.
    expect(rows[0].textContent).toContain("-40.00%");
    expect(rows[0].textContent).toContain("2020-01-06"); // peak date of trailing
    // Unrecovered episode shows a dash instead of a recovery date.
    expect(rows[0].textContent).toContain("—");
    // The recovered episode shows its real recovery date.
    expect(rows[1].textContent).toContain("2020-01-05");
  });

  it("shows an empty state for a series with no drawdowns", () => {
    const rising: EquitySeries = {
      dates: ["a", "b", "c"],
      curves: { Combined: [100, 110, 120] },
    };
    render(<DrawdownStatsTable equitySeries={rising} />);
    expect(screen.getByText(/no drawdown/i)).toBeTruthy();
  });

  it("shows an empty state when there is no equity series", () => {
    render(<DrawdownStatsTable equitySeries={null} />);
    expect(screen.getByText(/no drawdown/i)).toBeTruthy();
  });
});
