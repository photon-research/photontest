import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import DataQualityPanel from "../DataQualityPanel";
import type { QualityReport } from "@/api/data";

const clean: QualityReport = {
  source: "/data/prices.csv", symbols: 2, bars: 1000, first: "2024-01-02", last: "2025-12-31", wrong: 0, findings: [],
  columns: { C: { filled: 1000, lowest: 9.5, highest: 210.25, average: 152.123456 }, Score: { filled: 0, lowest: null, highest: null, average: null } },
  notes: ["Missing days were not checked: the prices do not say which exchange they are from."],
};
const split = { title: "A new price level overnight", meaning: "Most often a split.", wrong: true, count: 21, unit: "symbol",
  rows: Array.from({ length: 21 }, (_, i) => ({ name: `S${i}`, text: "2024-06-10  closes 1208.88, 121.79, 120.91" })) };
const early = { title: "Prices end early", meaning: "Right for a company that left the exchange.", wrong: false, count: 1, unit: "symbol",
  rows: [{ name: "OLD", text: "2024-03-01  the last bar, close 3" }] };

describe("DataQualityPanel", () => {
  it("says when nothing looks wrong, and what was not checked", () => {
    render(<DataQualityPanel report={clean} />);
    expect(screen.getByText("Nothing looks wrong.")).toBeTruthy();
    expect(screen.getByText("2 symbols, 1,000 bars, 2024-01-02 to 2025-12-31")).toBeTruthy();
    expect(screen.getByText(/Missing days were not checked/)).toBeTruthy();
  });

  it("shows the numbers of each column", () => {
    render(<DataQualityPanel report={clean} />);
    const cells = screen.getAllByRole("row").map((row) => Array.from(row.children, (cell) => cell.textContent));
    expect(cells).toEqual([["Column", "Filled", "Lowest", "Highest", "Average"], ["C", "1,000", "9.5", "210.25", "152.123"],
      ["Score", "0", "none", "none", "none"]]);
  });

  it("shows what looks wrong before what is good to know, and counts the rows it leaves out", () => {
    render(<DataQualityPanel report={{ ...clean, wrong: 21, findings: [split, early] }} />);
    expect(screen.getAllByRole("heading").map((heading) => heading.textContent)).toEqual(["Looks wrong", "Good to know"]);
    expect(screen.getByText("A new price level overnight: 21 symbols")).toBeTruthy();
    expect(screen.getByText("S19")).toBeTruthy();
    expect(screen.queryByText("S20")).toBeNull();
    expect(screen.getByText("and 1 more")).toBeTruthy();
    expect(screen.getByText("Prices end early: 1 symbol")).toBeTruthy();
    expect(screen.queryByText("Nothing looks wrong.")).toBeNull();
  });
});
