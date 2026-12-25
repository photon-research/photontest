import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";

vi.mock("../../compare/Workbench", () => ({
  default: (p: { scope: string; sessionName: (id: string) => string }) => (
    <div data-testid="workbench" data-scope={p.scope} data-name={p.sessionName("s1")} />
  ),
}));
const api = vi.hoisted(() => ({
  deleteRun: vi.fn(),
  promoteRun: vi.fn(),
  listRuns: vi.fn(),
  restoreRunVersion: vi.fn(),
  listComparisons: vi.fn(),
  createComparison: vi.fn(),
}));
vi.mock("@/api/runs", () => ({ deleteRun: api.deleteRun, promoteRun: api.promoteRun, listRuns: api.listRuns }));
vi.mock("@/api/runHistory", () => ({
  restoreRunVersion: api.restoreRunVersion,
  listComparisons: api.listComparisons,
  createComparison: api.createComparison,
  updateComparison: vi.fn(),
  deleteComparison: vi.fn(),
}));
vi.mock("@/api/compare", () => ({ getMetricRegistry: vi.fn().mockRejectedValue(new Error("offline")) }));

import RunsCompareTab from "../RunsCompareTab";
import { getScope, useCompareStore } from "@/stores/compareStore";
import type { RunSummary } from "@/types/run";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import { useSavedComparesStore } from "@/stores/savedComparesStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";

const run = (n: number, status = "completed"): RunSummary => ({
  id: `r${n}`,
  session_id: "s1",
  run_number: n,
  status: status as RunSummary["status"],
  sharpe: 1,
  cagr: 0.1049,
  max_dd: 0.45,
  error_message: null,
  created_at: "2026-10-06T00:00:00Z",
  duration_ms: 1,
  warning_count: 0,
});

const selected = () => getScope(useCompareStore.getState(), "session:s1").runs.map((r) => r.runId);

describe("RunsCompareTab", () => {
  beforeEach(() => {
    useCompareStore.setState({ scopes: {}, runColors: {} });
    useResultsViewStore.setState({ pinned: {}, linked: {}, pending: null });
    useRunHistoryStore.setState({ diff: null, viewRequest: null });
    useSavedComparesStore.setState({ sets: [], loaded: false });
    Object.values(api).forEach((fn) => fn.mockReset());
    api.deleteRun.mockResolvedValue(undefined);
    api.promoteRun.mockResolvedValue({});
    api.listComparisons.mockResolvedValue([]);
  });

  it("is the workbench scoped to this portfolio, with the latest five runs selected", () => {
    const runs = [1, 2, 3, 4, 5, 6, 7].map((n) => run(n));
    render(<RunsCompareTab sessionId="s1" sessionName="Momentum" runs={runs} />);
    expect(screen.getByTestId("workbench").getAttribute("data-scope")).toBe("session:s1");
    expect(screen.getByTestId("workbench").getAttribute("data-name")).toBe("Momentum");
    expect(selected()).toEqual(["r7", "r6", "r5", "r4", "r3"]);
  });

  it("ticks no run without a curve by itself", () => {
    const runs = [run(1), { ...run(2), kind: "rts_optimize" as const }, { ...run(3), kind: "rts_test" as const }, { ...run(4), kind: "rts_orders" as const }];
    render(<RunsCompareTab sessionId="s1" runs={runs} />);
    expect(selected()).toEqual(["r3", "r1"]);
  });

  it("selects nothing until a run has completed", () => {
    render(<RunsCompareTab sessionId="s1" runs={[run(1, "running"), run(2)]} />);
    expect(selected()).toEqual(["r2"]);
  });

  it("keeps a user's selection when reopened", () => {
    useCompareStore.getState().setRuns("session:s1", [{ sessionId: "s1", runId: "r1" }]);
    render(<RunsCompareTab sessionId="s1" runs={[run(1), run(2)]} />);
    expect(selected()).toEqual(["r1"]);
  });

  it("lists the run history newest first with CAGR, DD, Sharpe, trades and age", () => {
    const old = new Date(Date.now() - 3 * 3600_000).toISOString();
    render(<RunsCompareTab sessionId="s1" runs={[run(1), { ...run(2), label: "ma 50", trades: 42, created_at: old }]} />);
    const items = screen.getAllByRole("listitem").filter((li) => li.getAttribute("data-run-id"));
    expect(items.map((li) => li.getAttribute("data-run-id"))).toEqual(["r2", "r1"]);
    expect(within(items[0]).getByText("ma 50", { exact: false })).toBeTruthy();
    expect(within(items[0]).getByTestId("run-metrics").textContent).toBe("year 10.5% · fall 0.5% · S 1.00 · 42 tr · 3h ago");
  });

  it("pins a run as the baseline and badges it", async () => {
    const runs = [run(1), run(2)];
    api.listRuns.mockResolvedValue(runs);
    render(<RunsCompareTab sessionId="s1" runs={runs} />);
    expect(screen.queryByTestId("run-baseline-badge")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Pin run 1 as baseline" }));
    await waitFor(() => expect(api.promoteRun).toHaveBeenCalledWith("s1", "r1", { tags: ["baseline"] }));
    const badge = screen.getByTestId("run-baseline-badge");
    expect(badge.closest("li")?.getAttribute("data-run-id")).toBe("r1");
    expect(screen.getByRole("button", { name: "Unpin run 1 as baseline" })).toBeTruthy();
  });

  it("stars a run for the shortlist", async () => {
    render(<RunsCompareTab sessionId="s1" runs={[run(1), run(2)]} />);
    fireEvent.click(screen.getAllByRole("button", { name: "Add to shortlist" })[0]);
    await waitFor(() => expect(api.promoteRun).toHaveBeenCalledWith("s1", "r2", { favorite: true }));
    expect(screen.getAllByRole("button", { name: "Remove from shortlist" })).toHaveLength(1);
  });

  it("deletes a run", async () => {
    const onDeleteRun = vi.fn();
    useCompareStore.getState().setRuns("session:s1", [{ sessionId: "s1", runId: "r1" }, { sessionId: "s1", runId: "r2" }]);
    render(<RunsCompareTab sessionId="s1" runs={[run(1), run(2)]} onDeleteRun={onDeleteRun} />);
    fireEvent.click(screen.getByRole("button", { name: "Delete run 1" }));
    await waitFor(() => expect(onDeleteRun).toHaveBeenCalledWith("r1"));
    expect(api.deleteRun).toHaveBeenCalledWith("s1", "r1");
    expect(selected()).toEqual(["r2"]);
  });

  it("opens a run's script, and what changed since the previous run", () => {
    render(<RunsCompareTab sessionId="s1" sessionName="Momentum" runs={[run(1), run(2), run(3, "failed"), run(4)]} />);
    fireEvent.click(screen.getByRole("button", { name: "Open the script of run 2" }));
    expect(useRunHistoryStore.getState().viewRequest).toEqual({ sessionId: "s1", runId: "r2" });
    fireEvent.click(screen.getByRole("button", { name: "What changed in run 4" }));
    expect(useRunHistoryStore.getState().diff).toEqual({ a: "r2", b: "r4" }); // the failed run is skipped
    expect((screen.getByRole("button", { name: "What changed in run 1" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("restores a version after confirmation", async () => {
    api.restoreRunVersion.mockResolvedValue({});
    render(<RunsCompareTab sessionId="s1" runs={[run(1), run(2)]} />);
    fireEvent.click(screen.getByRole("button", { name: "Restore run 1" }));
    expect(api.restoreRunVersion).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Restore" }));
    await waitFor(() => expect(api.restoreRunVersion).toHaveBeenCalledWith("r1"));
  });

  it("saves the comparison under a name for this portfolio and restores it", async () => {
    api.createComparison.mockImplementation(async (body) => ({
      id: "c1", name: body.name, session_id: body.session_id, state: body.state, created_at: "t", updated_at: "t",
    }));
    render(<RunsCompareTab sessionId="s1" runs={[run(1), run(2), run(3)]} />);
    useCompareStore.getState().setBaseline("session:s1", "r1");
    fireEvent.click(screen.getByRole("button", { name: /Save current/ }));
    fireEvent.change(screen.getByLabelText("Comparison name"), { target: { value: "first three" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(api.createComparison).toHaveBeenCalled());
    const body = api.createComparison.mock.calls[0][0];
    expect(body.session_id).toBe("s1");
    expect(body.state.runs.map((r: { runId: string }) => r.runId)).toEqual(["r3", "r2", "r1"]);
    expect(body.state.baselineRunId).toBe("r1");

    useCompareStore.getState().setRuns("session:s1", [{ sessionId: "s1", runId: "r3" }]);
    fireEvent.click(await screen.findByRole("button", { name: "Load saved comparison first three" }));
    expect(selected()).toEqual(["r3", "r2", "r1"]);
    expect(getScope(useCompareStore.getState(), "session:s1").baselineRunId).toBe("r1");
  });
});
