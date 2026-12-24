import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

vi.mock("@/utils/csv", () => ({ downloadCsv: vi.fn() }));
vi.mock("@/utils/xlsx", () => ({ downloadXlsx: vi.fn() }));

import MCSummaryTable from "../MCSummaryTable";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import type { MetricDistribution, OriginalRank } from "@/types/analysis";

const SUMMARY: Record<string, MetricDistribution> = {
  sharpe: { mean: 1.2, median: 1.15, std: 0.3, p5: 0.7, p25: 1.0, p75: 1.4, p95: 1.7 },
  max_dd: { mean: -0.1, median: -0.09, std: 0.02, p5: -0.15, p25: -0.12, p75: -0.07, p95: -0.05 },
};

const RANK: Record<string, OriginalRank> = {
  sharpe: { value: 1.42, percentile: 80 },
  max_dd: { value: -0.08, percentile: 60 },
};

describe("MCSummaryTable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders a row per metric", () => {
    render(<MCSummaryTable summaryStats={SUMMARY} originalRank={RANK} />);
    expect(screen.getByText("Sharpe")).toBeTruthy();
    expect(screen.getByText("Worst fall")).toBeTruthy();
  });

  it("renders nothing without summary stats", () => {
    const { container } = render(<MCSummaryTable summaryStats={null} originalRank={null} />);
    expect(container.querySelector("table")).toBeNull();
  });

  it("exports summary to CSV (X17)", () => {
    render(<MCSummaryTable summaryStats={SUMMARY} originalRank={RANK} />);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    expect(downloadCsv).toHaveBeenCalledTimes(1);
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(filename).toMatch(/\.csv$/);
    expect(headers).toContain("Metric");
    expect(headers).toContain("Mean");
    expect(rows).toHaveLength(2);
    expect(rows[0][0]).toBe("Sharpe");
  });

  it("exports summary to XLSX with numeric cells", () => {
    render(<MCSummaryTable summaryStats={SUMMARY} originalRank={RANK} />);
    fireEvent.click(screen.getByTitle("Export to Excel (XLSX)"));
    expect(downloadXlsx).toHaveBeenCalledTimes(1);
    const [filename, sheets] = vi.mocked(downloadXlsx).mock.calls[0];
    expect(filename).toBe("monte-carlo-summary.xlsx");
    expect(sheets[0].columns.map((c) => c.header)).toEqual(["Metric", "Original", "Mean", "Median", "5th", "25th", "75th", "95th", "Rank"]);
    expect(sheets[0].rows[0]).toEqual(["Sharpe", 1.42, 1.2, 1.15, 0.7, 1.0, 1.4, 1.7, 80]);
  });

  it("colours the original's rank and shows a dash without a rank", () => {
    render(<MCSummaryTable summaryStats={SUMMARY} originalRank={{ sharpe: RANK.sharpe }} />);
    expect(screen.getByText("80th").className).toContain("text-yellow-400");
    expect(screen.getAllByText("—").length).toBe(2); // max_dd: original + rank
  });
});
