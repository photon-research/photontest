import { describe, it, expect } from "vitest";
import { gridTable, tableToCsvRows, wideTable } from "../chartData";

describe("wideTable", () => {
  it("joins series on the union of x values, blank where a series has none", () => {
    const table = wideTable("date", [
      { name: "A", x: ["2020-01-02", "2020-01-03"], y: [1, 2] },
      { name: "B", x: ["2020-01-01", "2020-01-03"], y: [10, 30] },
    ]);
    expect(table.headers).toEqual(["date", "A", "B"]);
    expect(table.rows).toEqual([
      ["2020-01-01", null, 10],
      ["2020-01-02", 1, null],
      ["2020-01-03", 2, 30],
    ]);
  });

  it("keeps one series in its own x order and sorts numeric x numerically", () => {
    expect(wideTable("p", [{ name: "S", x: ["slow", "fast"], y: [1, 2] }]).rows).toEqual([["slow", 1], ["fast", 2]]);
    const rows = wideTable("i", [
      { name: "a", x: [10, 2], y: [1, 2] },
      { name: "b", x: [1], y: [3] },
    ]).rows;
    expect(rows.map((r) => r[0])).toEqual([1, 2, 10]);
  });
});

describe("gridTable", () => {
  it("exports a heatmap as rows x columns", () => {
    expect(gridTable("year", ["Jan", "Feb"], ["2020", "2021"], [[0.01, null], [0.02, -0.03]])).toEqual({
      headers: ["year", "Jan", "Feb"],
      rows: [["2020", 0.01, null], ["2021", 0.02, -0.03]],
    });
  });
});

describe("tableToCsvRows", () => {
  it("blanks missing and non-finite numbers", () => {
    expect(tableToCsvRows({ headers: ["a", "b", "c", "d"], rows: [["x", 1.5, null, Number.NaN]] })).toEqual([["x", "1.5", "", ""]]);
  });
});
