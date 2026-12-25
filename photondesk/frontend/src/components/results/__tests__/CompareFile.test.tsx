import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import CompareFile from "../CompareFile";
import type { RunResult } from "@/types/run";

const api = vi.hoisted(() => ({ compareRunWithFile: vi.fn() }));
vi.mock("@/api/runs", () => api);
const csv = vi.hoisted(() => ({ downloadCsv: vi.fn() }));
vi.mock("@/utils/csv", () => csv);

const run = { id: "r1", session_id: "s1", run_number: 7, status: "completed", equity_series: { dates: [], curves: {} }, trades: [{}], target: null } as unknown as RunResult;
const order = (n: number, over = {}) => ({
  strategy: "Dips", symbol: `S${n}`, side: n % 2 ? 1 : -1, day: `2024-01-${10 + n}T00:00:00`, day_f: `2024-01-${10 + n}T00:00:00`, shares_f: 10,
  price_f: 50.25, day_r: `2024-01-${10 + n}T00:00:00`, shares_r: 10, price_r: 50.25, late: 0, differs: false, ...over,
});
const orders = [0, 1, 2, 3, 4, 5, 6, 7].map((n) => order(n));
orders[4] = order(4, { late: 1, day_f: "2024-01-15T00:00:00", differs: true });
orders[7] = order(7, { shares_r: null, price_r: null, day_r: null, differs: true });

function drop(text = "a,b") {
  const file = new File([text], "trades.csv");
  Object.defineProperty(file, "text", { value: async () => text });
  fireEvent.drop(screen.getByRole("dialog"), { dataTransfer: { files: [file] } });
}

describe("CompareFile", () => {
  beforeEach(() => {
    csv.downloadCsv.mockReset();
    api.compareRunWithFile.mockReset().mockResolvedValue({ line: "The same until 14 Jan 2024.", notes: ["Left out: 1 fill."], first: 4, orders });
  });

  it("shows the answer, its notes and the orders around the first difference, then all or only the different ones", async () => {
    render(<CompareFile run={run} className="" />);
    fireEvent.click(screen.getByText("Compare with a file"));
    drop();
    await waitFor(() => expect(screen.getByTestId("compare-file-line").textContent).toBe("The same until 14 Jan 2024."));
    expect(api.compareRunWithFile).toHaveBeenCalledWith("s1", "r1", { name: "trades.csv", text: "a,b" });
    expect(screen.getByText("Left out: 1 fill.")).toBeTruthy();
    const rows = () => within(screen.getByRole("table")).getAllByRole("row").slice(1);
    expect(rows().map((row) => /S\d/.exec(row.textContent!)![0])).toEqual(["S2", "S3", "S4", "S5", "S6"]);
    expect(rows().filter((row) => row.getAttribute("aria-current"))).toHaveLength(1);
    expect(rows()[2].getAttribute("aria-current")).toBe("true");
    expect(rows()[2].textContent).toContain("file 2024-01-15");
    fireEvent.click(screen.getByText("Show all orders (8)"));
    expect(rows()).toHaveLength(8);
    fireEvent.click(screen.getByLabelText("Only different ones (2)"));
    expect(rows()).toHaveLength(2);
    expect(rows()[1].textContent).toMatch(/50\.25--$/);
    fireEvent.click(screen.getByText("Download as CSV"));
    const [name, head, body] = csv.downloadCsv.mock.calls[0];
    expect([name, head.length, body.length]).toEqual(["compared-run-7.csv", 10, 8]);
    expect(body[7]).toEqual(["Dips", "2024-01-17", "", "S7", "buy", "10", "50.25", "", "", "yes"]);
  });

  it("says only the program's own sentence for a file it cannot read, and forgets the last answer", async () => {
    render(<CompareFile run={run} className="" />);
    fireEvent.click(screen.getByText("Compare with a file"));
    drop();
    await waitFor(() => screen.getByTestId("compare-file-line"));
    api.compareRunWithFile.mockRejectedValue(new Error('400: {"detail":"I cannot read trades.csv. I need a day."}'));
    drop("odd");
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("I cannot read trades.csv. I need a day."));
    expect(screen.queryByTestId("compare-file-line")).toBeNull();
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("is not there for a run that kept no trades", () => {
    render(<CompareFile run={{ ...run, trades: [] } as RunResult} className="" />);
    expect(screen.queryByText("Compare with a file")).toBeNull();
  });
});
