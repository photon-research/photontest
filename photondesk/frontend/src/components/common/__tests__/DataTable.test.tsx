import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import DataTable, { gradientNorms, numFmtForUnit, sortRows, tableMatrix, tableXlsxSheet, type DataColumn } from "../DataTable";

interface Row { id: string; name: string; sharpe: number | null; dd: number | null; group: string }

const ROWS: Row[] = [
  { id: "a", name: "Alpha", sharpe: 1.2, dd: 5, group: "x" },
  { id: "b", name: "Beta", sharpe: null, dd: 3, group: "y" },
  { id: "c", name: "Gamma", sharpe: Infinity, dd: 9, group: "x" },
  { id: "d", name: "Delta", sharpe: 0.4, dd: 5, group: "y" },
];

const fmt = (v: number | null) => (v === null ? "—" : v === Infinity ? "∞" : v.toFixed(2));
const COLUMNS: DataColumn<Row>[] = [
  { key: "name", label: "Run", align: "left", text: (r) => r.name },
  { key: "group", label: "Group", align: "left", text: (r) => r.group },
  { key: "sharpe", label: "Sharpe", value: (r) => r.sharpe, text: (r) => fmt(r.sharpe), polarity: "higher" },
  { key: "dd", label: "MaxDD", value: (r) => r.dd, text: (r) => fmt(r.dd), polarity: "lower" },
];

const names = () => screen.getAllByRole("row").slice(1).map((tr) => within(tr).getAllByRole("cell")[0].textContent);

describe("DataTable", () => {
  it("renders ∞ and — instead of 0", () => {
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" />);
    expect(screen.getByText("∞")).toBeTruthy();
    expect(screen.getByText("—")).toBeTruthy();
    expect(screen.queryByText("0.00")).toBeNull();
  });

  it("sorts missing values last in both directions and ∞ first when descending", () => {
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" />);
    fireEvent.click(screen.getByText("Sharpe"));
    expect(names()).toEqual(["Gamma", "Alpha", "Delta", "Beta"]);
    fireEvent.click(screen.getByText("Sharpe"));
    expect(names()).toEqual(["Delta", "Alpha", "Gamma", "Beta"]);
  });

  it("Shift+click adds a second sort level", () => {
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" />);
    fireEvent.click(screen.getByText("Group")); // desc: y first
    fireEvent.click(screen.getByText("MaxDD"), { shiftKey: true }); // then MaxDD desc
    expect(names()).toEqual(["Delta", "Beta", "Gamma", "Alpha"]);
    expect(screen.getAllByTestId("sort-indicator")).toHaveLength(2);
  });

  it("moves row focus with the arrow keys and passes other keys to the row", () => {
    const onFocusChange = vi.fn();
    const onRowKeyDown = vi.fn();
    render(
      <DataTable columns={COLUMNS} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" focusedKey="a" onFocusChange={onFocusChange} onRowKeyDown={onRowKeyDown} />,
    );
    const grid = screen.getByRole("grid", { name: "t" });
    fireEvent.keyDown(grid, { key: "ArrowDown" });
    expect(onFocusChange).toHaveBeenCalledWith("b");
    fireEvent.keyDown(grid, { key: "b" });
    expect(onRowKeyDown.mock.calls[0][0].id).toBe("a");
  });
});

describe("DataTable helpers", () => {
  it("gradient: best is 1 by polarity, missing and neutral get none", () => {
    const sharpe = gradientNorms(ROWS, COLUMNS[2]);
    expect(sharpe).toEqual([expect.closeTo(1, 6), null, 1, 0]);
    const dd = gradientNorms(ROWS, COLUMNS[3]);
    expect(dd[1]).toBe(1); // smallest drawdown is best
    expect(gradientNorms(ROWS, { ...COLUMNS[3], polarity: "neutral" })).toEqual([null, null, null, null]);
  });

  it("tableMatrix gives headers then the displayed text", () => {
    const matrix = tableMatrix(COLUMNS, sortRows(ROWS, COLUMNS, [{ key: "dd", desc: false }]));
    expect(matrix[0]).toEqual(["Run", "Group", "Sharpe", "MaxDD"]);
    expect(matrix[1]).toEqual(["Beta", "y", "—", "3.00"]);
  });

  it("calls onRowClick with the clicked row", () => {
    const onRowClick = vi.fn();
    render(<DataTable columns={COLUMNS} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" onRowClick={onRowClick} />);
    fireEvent.click(screen.getByText("Gamma"));
    expect(onRowClick).toHaveBeenCalledWith(ROWS[2]);
  });

  it("builds an XLSX sheet: finite values numeric, missing and infinite as text", () => {
    const columns = COLUMNS.map((c) => (c.key === "sharpe" ? { ...c, numFmt: "0.00" } : c));
    const sheet = tableXlsxSheet("Runs", columns, ROWS);
    expect(sheet.name).toBe("Runs");
    expect(sheet.columns).toEqual([
      { header: "Run", numFmt: undefined },
      { header: "Group", numFmt: undefined },
      { header: "Sharpe", numFmt: "0.00" },
      { header: "MaxDD", numFmt: undefined },
    ]);
    expect(sheet.rows[0]).toEqual(["Alpha", "x", 1.2, 5]);
    expect(sheet.rows[1]).toEqual(["Beta", "y", "—", 3]);
    expect(sheet.rows[2]).toEqual(["Gamma", "x", "∞", 9]);
  });

  it("maps registry units to Excel number formats", () => {
    expect(numFmtForUnit("fraction")).toBe("0.00%");
    expect(numFmtForUnit("pct")).toBe('0.00"%"');
    expect(numFmtForUnit("money")).toBe("#,##0.00");
    expect(numFmtForUnit("ratio")).toBe("0.00");
    expect(numFmtForUnit("int")).toBe("0");
    expect(numFmtForUnit("count")).toBe("0.0");
    expect(numFmtForUnit(undefined)).toBeUndefined();
  });

  it("renders headerExtra without sorting when it is clicked", () => {
    const onPin = vi.fn();
    const columns = COLUMNS.map((c) =>
      c.key === "sharpe" ? { ...c, headerExtra: <button type="button" aria-label="Pin Sharpe" onClick={onPin}>p</button> } : c,
    );
    render(<DataTable columns={columns} rows={ROWS} rowKey={(r) => r.id} ariaLabel="t" />);
    fireEvent.click(screen.getByLabelText("Pin Sharpe"));
    expect(onPin).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("sort-indicator")).toBeNull();
  });
});
