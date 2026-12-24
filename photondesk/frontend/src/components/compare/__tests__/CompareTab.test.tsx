import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";

const api = vi.hoisted(() => ({
  listRecentRuns: vi.fn(),
  listRuns: vi.fn(),
  promoteRun: vi.fn(),
  listSessions: vi.fn(),
}));
vi.mock("@/api/runs", () => ({ listRecentRuns: api.listRecentRuns, listRuns: api.listRuns, promoteRun: api.promoteRun }));
vi.mock("@/api/sessions", () => ({ listSessions: api.listSessions }));
vi.mock("../Workbench", () => ({ default: () => <div data-testid="workbench" /> }));
vi.mock("../SavedComparisons", () => ({ default: () => null }));

import CompareTab from "../CompareTab";
import { useSessionStore } from "@/stores/sessionStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";

const item = (id: string, session: string, tags: string[] = []) => ({
  id, session_id: session, session_name: session === "s1" ? "Trend" : "Carry", run_number: 1, status: "completed",
  created_at: new Date(Date.now() - 2 * 3600_000).toISOString(), duration_ms: 1, sharpe: 1.5, cagr: 0.2, max_dd: 9,
  cagr_mdd: null, trades: 30, win_rate: null, profit_factor: null, warning_count: 0, tags,
});

describe("CompareTab run browser (G5)", () => {
  beforeEach(() => {
    api.listSessions.mockResolvedValue([{ id: "s1", name: "Trend", run_count: 1 }]);
    api.listRecentRuns.mockImplementation(async (p: { session_id?: string }) => ({
      items: [item("a", "s1", ["baseline"]), { ...item("b", "s2"), source_kind: "agent" }].filter((r) => !p.session_id || r.session_id === p.session_id),
      total: 2,
    }));
    useSessionStore.setState({ activeSessionId: "s1" });
    useResultsViewStore.setState({ pinned: {}, linked: {}, pending: null });
  });

  it("rows show CAGR, DD, Sharpe, trades, age and the baseline badge", async () => {
    render(<CompareTab />);
    const list = await screen.findByRole("list", { name: "Runs" });
    await waitFor(() => expect(within(list).getAllByTestId("run-metrics")).toHaveLength(2));
    const first = within(list).getAllByRole("listitem")[0];
    expect(within(first).getByTestId("run-metrics").textContent).toBe("year 20.0% · fall 9.0% · S 1.50 · 30 tr · 2h ago");
    expect(within(first).getByTestId("run-baseline-badge")).toBeTruthy();
    expect(within(list).getAllByTestId("run-baseline-badge")).toHaveLength(1);
    const agent = within(list).getAllByTestId("run-agent-badge");
    expect(agent).toHaveLength(1);
    expect(agent[0].closest("li")?.getAttribute("data-run-id")).toBe("b");
  });

  it("'This script' keeps only the runs of the open portfolio", async () => {
    render(<CompareTab />);
    const list = await screen.findByRole("list", { name: "Runs" });
    await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(2));
    fireEvent.click(screen.getByRole("button", { name: "This script" }));
    await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(1));
    expect(api.listRecentRuns).toHaveBeenLastCalledWith(expect.objectContaining({ session_id: "s1" }));
  });
});
