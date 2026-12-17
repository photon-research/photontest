import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

vi.mock("@/utils/csv", () => ({ downloadCsv: vi.fn() }));
vi.mock("@/utils/xlsx", () => ({ downloadXlsx: vi.fn() }));

import WFWindowsTable from "../WFWindowsTable";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import type { WFWindow } from "@/types/analysis";

const MOCK_WINDOWS: WFWindow[] = [
  { window_number: 1, is_start: "2020-01-02", is_end: "2020-12-31",
    oos_start: "2021-01-04", oos_end: "2021-03-31",
    oos_return: 0.032, oos_sharpe: 1.15, oos_max_dd: -0.045, oos_trades: 12, profitable: true },
  { window_number: 2, is_start: "2020-04-01", is_end: "2021-03-31",
    oos_start: "2021-04-01", oos_end: "2021-06-30",
    oos_return: -0.011, oos_sharpe: -0.32, oos_max_dd: -0.062, oos_trades: 8, profitable: false },
];

describe("WFWindowsTable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders correct number of rows", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    const rows = screen.getAllByRole("row");
    // header + 2 data rows
    expect(rows).toHaveLength(3);
  });

  it("shows window dates", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    expect(screen.getByText("2020-01-02")).toBeTruthy();
    expect(screen.getAllByText("2021-03-31").length).toBeGreaterThanOrEqual(1);
  });

  it("colors positive returns green", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    expect(screen.getByText("+3.2%")).toBeTruthy();
  });

  it("renders nothing for empty windows", () => {
    render(<WFWindowsTable windows={[]} />);
    expect(screen.getByText(/No windows/)).toBeTruthy();
  });

  it("omits the Best Config + IS columns for legacy OOS-only windows", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    expect(screen.queryByRole("columnheader", { name: /best config/i })).toBeNull();
    expect(screen.queryByRole("columnheader", { name: /sharpe.*is/i })).toBeNull();
  });

  it("renders paired IS/OOS columns + a Best Config column for true-WFO windows (§4.b/§5.1)", () => {
    const wfoWindows: WFWindow[] = [
      {
        ...MOCK_WINDOWS[0],
        paired_metrics: true,
        is_return: 0.051,
        is_sharpe: 1.42,
        is_max_dd: -0.038,
        best_config: { "engine.max_positions": 10 },
      },
    ];
    render(<WFWindowsTable windows={wfoWindows} />);
    // Paired IS/OOS metric headers (grouped by metric, §5.1).
    expect(screen.getByRole("columnheader", { name: /sharpe.*is/i })).toBeTruthy();
    expect(screen.getByRole("columnheader", { name: /sharpe.*oos/i })).toBeTruthy();
    // Per-window winning config.
    expect(screen.getByRole("columnheader", { name: /best config/i })).toBeTruthy();
    expect(screen.getByText(/max_positions\s*=\s*10/i)).toBeTruthy();
    // The IS Sharpe value is shown alongside the OOS Sharpe.
    expect(screen.getByText("1.42")).toBeTruthy();
  });

  it("shows and exports paired OOS annualized return, while legacy rows remain cumulative", () => {
    const paired: WFWindow[] = [
      {
        ...MOCK_WINDOWS[0],
        paired_metrics: true,
        is_return: 0.051,
        is_sharpe: 1.42,
        oos_annualized_return: 0.12,
      },
    ];
    render(<WFWindowsTable windows={paired} />);

    expect(screen.getByRole("columnheader", { name: "Return OOS (ann.)" })).toBeTruthy();
    expect(screen.getByText("+12.0%")).toBeTruthy();
    expect(screen.queryByText("+3.2%")).toBeNull();
    fireEvent.click(screen.getByTitle("Export to CSV"));
    const [, csvHeaders, csvRows] = vi.mocked(downloadCsv).mock.calls[0];
    const csvReturnIndex = csvHeaders.indexOf("OOS Return (ann.)");
    expect(csvRows[0][csvReturnIndex]).toBe("0.12");

    fireEvent.click(screen.getByTitle("Export to Excel (XLSX)"));
    const [, sheets] = vi.mocked(downloadXlsx).mock.calls[0];
    const xlsxHeaders = sheets[0].columns.map((c) => c.header);
    const xlsxReturnIndex = xlsxHeaders.indexOf("Return OOS (ann.)");
    expect(sheets[0].rows[0][xlsxReturnIndex]).toBe(0.12);

    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    expect(screen.getByRole("columnheader", { name: "Return (cum.)" })).toBeTruthy();
    expect(screen.getByText("+3.2%")).toBeTruthy();
  });

  it("leaves a missing true-WFO annualized OOS return blank instead of showing cumulative return", () => {
    const paired: WFWindow[] = [{
      ...MOCK_WINDOWS[0],
      paired_metrics: true,
      is_return: null,
      is_sharpe: null,
      oos_annualized_return: null,
    }];
    render(<WFWindowsTable windows={paired} />);
    expect(screen.getByRole("columnheader", { name: "Return OOS (ann.)" })).toBeTruthy();
    expect(screen.getAllByText("—").length).toBeGreaterThan(0);
    expect(screen.queryByText("+3.2%")).toBeNull();
  });

  it("exports windows to CSV (X17)", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    fireEvent.click(screen.getByTitle("Export to CSV"));
    expect(downloadCsv).toHaveBeenCalledTimes(1);
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(filename).toMatch(/\.csv$/);
    expect(headers).toContain("Return (cum.)");
    expect(rows).toHaveLength(2);
    // first window: window_number=1
    expect(rows[0][0]).toBe("1");
  });

  it("exports windows to XLSX with numeric return cells", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    fireEvent.click(screen.getByTitle("Export to Excel (XLSX)"));
    const [filename, sheets] = vi.mocked(downloadXlsx).mock.calls[0];
    expect(filename).toBe("rolling-oos-windows.xlsx");
    const headers = sheets[0].columns.map((c) => c.header);
    const oos = headers.indexOf("Return (cum.)");
    expect(sheets[0].columns[oos].numFmt).toBe("0.0%");
    expect(sheets[0].rows[0][oos]).toBe(0.032);
    expect(sheets[0].rows[1][headers.indexOf("Result")]).toBe("loss");
  });

  it("sorts windows by OOS Sharpe when its header is clicked", () => {
    render(<WFWindowsTable windows={MOCK_WINDOWS} />);
    fireEvent.click(screen.getByRole("columnheader", { name: "Sharpe" }));
    fireEvent.click(screen.getByRole("columnheader", { name: "Sharpe" })); // ascending
    const first = screen.getAllByRole("row")[1];
    expect(first.textContent).toContain("-0.32");
  });
});
