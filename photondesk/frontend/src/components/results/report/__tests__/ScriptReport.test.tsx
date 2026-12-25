import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, within } from "@testing-library/react";

const api = vi.hoisted(() => ({ getReport: vi.fn(), startReport: vi.fn(), cancelReport: vi.fn() }));
vi.mock("@/api/scriptReports", () => api);
vi.mock("@/plotly", () => ({ Plot: ({ data }: { data: unknown }) => <div data-testid="plot" data-traces={JSON.stringify(data)} /> }));

import { useScriptReport } from "@/hooks/useScriptReport";
import ScriptReport from "../ScriptReport";
import { reportBars, settingsRange } from "../ReportPicture";
import type { ReportAnswer, ReportLine, ScriptReportJob } from "@/api/scriptReports";

const answer = (id: string, over: Partial<ReportAnswer> = {}): ReportAnswer =>
  ({ id, title: `T ${id}`, how: "how", table: [["", "a", "b"], [["row", "1", "2"]]], notes: ["a note"], look_closer: null, numbers: null, ...over });
const job = (over: Partial<ScriptReportJob> = {}): ScriptReportJob =>
  ({ id: "j", status: "running", request: {}, message: "about 40 s. Cancelling keeps the answers so far.", report: null, differs: [], error: null, ...over });

function Page() {
  const report = useScriptReport("s1", "r1", "robust");
  return <ScriptReport report={report} about="Six questions." start={() => report.start({ again: !!report.job })} />;
}
const settle = async (ms = 0) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };

describe("ScriptReport", () => {
  beforeEach(() => { vi.useFakeTimers(); Object.values(api).forEach((f) => f.mockReset().mockResolvedValue(undefined)); });

  it("starts, shows each answer as it gets ready, and keeps them after Cancel", async () => {
    api.getReport.mockResolvedValue(null);
    render(<Page />);
    await settle();
    expect(screen.getByText("Six questions.")).toBeTruthy();
    api.getReport.mockResolvedValue(job());
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await settle();
    expect(api.startReport).toHaveBeenCalledWith("s1", "r1", "robust", { again: false });
    expect(screen.getByRole("status").textContent).toBe("about 40 s. Cancelling keeps the answers so far.");
    api.getReport.mockResolvedValue(job({ report: { answers: [answer("best_trades", { look_closer: "only 4 trades" })] } }));
    await settle(1000);
    expect(screen.getByTestId("answer-best_trades").textContent).toContain("look closer: only 4 trades");
    // A page that misses one answer of the server asks again.
    api.getReport.mockRejectedValueOnce(new Error("offline"));
    await settle(1000);
    api.getReport.mockResolvedValue(job({ status: "cancelled", report: { answers: [answer("best_trades")] } }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await settle();
    expect(api.cancelReport).toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toContain("The answers that were ready stay below.");
    expect(screen.getByTestId("answer-best_trades")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Run again" })).toBeTruthy();
  });

  it("shows the backend's sentences above, any number of columns, and the answers in the backend's order", async () => {
    const wide = answer("settings", { table: [["", "a", "b", "c", "d"], [["x", "1", "2", "3", "4"]]] });
    api.getReport.mockResolvedValue(job({ status: "completed", message: null, differs: ["The script was edited after this run."], report: { answers: [wide, answer("costs"), answer("best_trades"), answer("new_one")], tries: "at least 3", tries_note: "kept in a file" } }));
    render(<Page />);
    await settle();
    expect(screen.getByText("The script was edited after this run.")).toBeTruthy();
    expect(screen.getByText("at least 3").title).toBe("kept in a file");
    expect(screen.getAllByRole("heading").map((h) => h.textContent)).toEqual(["T settings", "T costs", "T best_trades", "T new_one"]);
    expect(screen.getByTestId("answer-settings").querySelectorAll("td")).toHaveLength(5);
    expect(screen.queryByTestId("plot")).toBeNull();
  });

  it("puts one line per question on top and shows its numbers on a click", async () => {
    const line = (id: string, answer: ReportLine["answer"]): ReportLine => ({ id, question: `Q ${id}?`, answer, line: `Because ${id}.` });
    api.getReport.mockResolvedValue(job({ report: { answers: [answer("costs"), answer("settings", { look_closer: "a; b" }), answer("timing")], conclusion: [line("settings", "look closer"), line("costs", "fine")] } }));
    render(<Page />);
    await settle();
    const lines = within(screen.getByTestId("conclusion")).getAllByRole("group");
    expect(lines.map((row) => row.textContent)).toEqual(["look closerQ settings?Because settings.", "fineQ costs?Because costs.", "T timing"]);
    expect(screen.queryByTestId("answer-settings")).toBeNull();
    fireEvent.click(screen.getByText("Because settings."));
    await settle();
    expect(screen.getByTestId("answer-settings").textContent).toContain("look closer: a; b");
    expect(screen.queryByTestId("answer-costs")).toBeNull();
  });

  it("says why a report could not start", async () => {
    api.getReport.mockResolvedValue(null);
    api.startReport.mockRejectedValue(new Error('409: {"detail":"Say \\"why\\" first"}'));
    render(<Page />);
    await settle();
    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await settle();
    expect(screen.getByRole("alert").textContent).toBe('Say "why" first');
  });
});

describe("report pictures", () => {
  it("draws costs, groups, years and the path in percent, and nothing it does not know", () => {
    expect(reportBars(answer("costs", { numbers: { steps: [{ step: "1x", annual_return_pct: 11 }, { step: "2x", error: "no" }] } }))).toEqual({ labels: ["1x"], series: [{ name: "a year", values: [11] }] });
    expect(reportBars(answer("groups", { numbers: { groups: ["lowest", "highest"], bars: { 1: { average: [0.5, null] } } } }))).toEqual({ labels: ["lowest", "highest"], series: [{ name: "1 bar", values: [50, null] }] });
    expect(reportBars(answer("years", { numbers: { 5: { 2020: { value: 0.25 } }, 20: { 2021: { value: 0.5 } } } }))).toEqual({ labels: ["2020", "2021"], series: [{ name: "5 bars", values: [25, null] }, { name: "20 bars", values: [null, 50] }] });
    expect(reportBars(answer("path", { numbers: { 0: 0.1, 1: 0.5, "-5": -0.25 } }))).toEqual({ labels: ["before 5", "day 0", "after 1"], series: [{ name: "difference", values: [-25, 10, 50] }] });
    expect(reportBars(answer("timing", { numbers: { later: [{ days: 0, annual: 12 }, { days: 5, annual: 8 }] } }))).toEqual({ labels: ["as held", "5 later"], series: [{ name: "a year", values: [12, 8] }] });
    expect(reportBars(answer("day", { numbers: { days: [{ day: "as written", annual_return_pct: 12 }, { day: "Monday", error: "no" }] } }))).toEqual({ labels: ["as written"], series: [{ name: "a year", values: [12] }] });
    expect(reportBars(answer("market"))).toBeNull();
    expect(reportBars(answer("groups"))).toBeNull();
  });

  it("puts the script's own setting on the line of the nearby ones", () => {
    expect(settingsRange(answer("settings", { numbers: { own: { annual_return_pct: 11.7 }, annual_return_pct: [9.9, 11, 12.5] } }))).toEqual({ nearby: [9.9, 11, 12.5], own: 11.7 });
    expect(settingsRange(answer("settings"))).toBeNull();
  });
});
