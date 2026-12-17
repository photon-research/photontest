import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import DataPreviewTable from "../DataPreviewTable";

describe("DataPreviewTable", () => {
  const samplePreview = {
    path: "/data/test.csv",
    columns: ["date", "close", "volume"],
    rows: [
      { date: "2024-01-01", close: "100.5", volume: "1000" },
      { date: "2024-01-02", close: "101.0", volume: null },
    ],
    row_count: 500,
  };

  it("renders column headers", () => {
    render(<DataPreviewTable preview={samplePreview} />);
    expect(screen.getByText("date")).toBeTruthy();
    expect(screen.getByText("close")).toBeTruthy();
    expect(screen.getByText("volume")).toBeTruthy();
  });

  it("renders row values", () => {
    render(<DataPreviewTable preview={samplePreview} />);
    expect(screen.getByText("100.5")).toBeTruthy();
    expect(screen.getByText("101.0")).toBeTruthy();
  });

  it("renders null values as dash", () => {
    render(<DataPreviewTable preview={samplePreview} />);
    expect(screen.getByText("—")).toBeTruthy();
  });

  it("shows row count footer", () => {
    render(<DataPreviewTable preview={samplePreview} />);
    expect(screen.getByText(/Showing 2 of 500 rows/)).toBeTruthy();
  });

  it("handles empty rows", () => {
    render(
      <DataPreviewTable
        preview={{ path: "/x.csv", columns: ["a"], rows: [], row_count: 0 }}
      />
    );
    expect(screen.getByText("a")).toBeTruthy();
    expect(screen.getByText(/Showing 0 of 0/)).toBeTruthy();
  });
});
