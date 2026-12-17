import { describe, it, expect } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import DataQualityPanel from "../DataQualityPanel";

import type { QualityReport } from "@/api/data";

const mockReport: QualityReport = {
  path: "/data/test.csv",
  row_count: 1000,
  column_count: 7,
  columns: ["Date", "Open", "High", "Low", "Close", "Volume", "Symbol"],
  missing_values: { Close: 5, Volume: 2 },
  duplicate_rows: 3,
  symbols: ["AAPL", "MSFT"],
  date_range: ["2024-01-01", "2024-12-31"],
  date_gaps: 1,
  is_intraday: false,
  ohlc_sanity: {
    detected: true,
    high_lt_low: 0,
    high_not_max: 0,
    low_not_min: 0,
    negative_prices: 0,
    total_violations: 0,
  },
  numeric_stats: {
    Close: { min: 95.0, max: 210.0, mean: 152.5, zeros: 0, negative: 0 },
  },
};

describe("DataQualityPanel", () => {
  it("shows row and column counts", () => {
    render(<DataQualityPanel report={mockReport} />);
    expect(screen.getByText("1,000")).toBeTruthy();
    expect(screen.getByText("7")).toBeTruthy();
  });

  it("shows missing value warnings", () => {
    render(<DataQualityPanel report={mockReport} />);
    expect(screen.getAllByText(/Close/).length).toBeGreaterThan(0);
    expect(screen.getByText(/5 missing/)).toBeTruthy();
  });

  it("shows symbols", () => {
    render(<DataQualityPanel report={mockReport} />);
    expect(screen.getByText("AAPL")).toBeTruthy();
    expect(screen.getByText("MSFT")).toBeTruthy();
  });

  it("shows date range", () => {
    render(<DataQualityPanel report={mockReport} />);
    expect(screen.getByText(/2024-01-01/)).toBeTruthy();
    expect(screen.getByText(/2024-12-31/)).toBeTruthy();
  });

  it("reports OHLC valid when no violations", () => {
    render(<DataQualityPanel report={mockReport} />);
    expect(screen.getByText(/OHLC Sanity/i)).toBeTruthy();
    expect(screen.getByText(/valid/i)).toBeTruthy();
  });

  it("surfaces OHLC sanity violations with breakdown", () => {
    const bad: QualityReport = {
      ...mockReport,
      ohlc_sanity: {
        detected: true,
        high_lt_low: 2,
        high_not_max: 1,
        low_not_min: 0,
        negative_prices: 3,
        total_violations: 6,
      },
    };
    render(<DataQualityPanel report={bad} />);
    expect(screen.getByText(/6/)).toBeTruthy();
    expect(screen.getByText(/high < low/i)).toBeTruthy();
    expect(screen.getByText(/negative/i)).toBeTruthy();
  });

  it("hides OHLC section when columns not detected", () => {
    const noOhlc: QualityReport = {
      ...mockReport,
      ohlc_sanity: {
        detected: false,
        high_lt_low: 0,
        high_not_max: 0,
        low_not_min: 0,
        negative_prices: 0,
        total_violations: 0,
      },
    };
    render(<DataQualityPanel report={noOhlc} />);
    expect(screen.queryByText(/OHLC/i)).toBeNull();
  });

  it("labels intraday data and pluralizes gaps", () => {
    const intraday: QualityReport = { ...mockReport, is_intraday: true, date_gaps: 2 };
    render(<DataQualityPanel report={intraday} />);
    expect(screen.getByText(/intraday/i)).toBeTruthy();
    expect(screen.getByText(/2 gaps/)).toBeTruthy();
  });

  it("shows numeric column stats in a sortable table", () => {
    const report: QualityReport = {
      ...mockReport,
      numeric_stats: {
        Close: { min: 95.0, max: 210.0, mean: 152.5, zeros: 0, negative: 0 },
        Volume: { min: 10, max: 900, mean: 300, zeros: 0, negative: 0 },
      },
    };
    render(<DataQualityPanel report={report} />);
    const grid = screen.getByRole("grid", { name: "Numeric column stats" });
    expect(within(grid).getByText("152.50")).toBeTruthy();
    fireEvent.click(within(grid).getByRole("columnheader", { name: "Max" }));
    const first = within(grid).getAllByRole("row")[1];
    expect(first.textContent).toContain("Volume");
  });
});
