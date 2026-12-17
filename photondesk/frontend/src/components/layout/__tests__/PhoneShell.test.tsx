import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const progress = vi.hoisted(() => ({ value: { done: false, error: null as string | null, cancelled: false, percent: 0 } }));
vi.mock("@/hooks/useRunProgress", () => ({ useRunProgress: () => progress.value }));
vi.mock("@/components/layout/PhoneScriptEditor", () => ({
  default: ({ onTest }: { onTest?: (text: string) => void }) => <button type="button" onClick={() => onTest?.("Strategy: T\n")}>Test</button>,
}));
vi.mock("@/api/runs", () => ({
  startRun: vi.fn(async () => ({ id: "r3", session_id: "s1", run_number: 3, status: "pending" })),
  listRuns: vi.fn(async () => [
    { id: "r1", session_id: "s1", run_number: 1, status: "completed", created_at: "2026-11-01T10:00:00" },
    { id: "r2", session_id: "s1", run_number: 2, status: "completed", created_at: "2026-11-02T10:00:00" },
  ]),
  listRecentRuns: vi.fn(async () => ({
    items: [{ id: "r2", session_id: "s1", session_name: "Trend", run_number: 2, status: "completed",
      created_at: "2026-11-02T10:00:00", cagr: null, max_dd: null, trades: 4, source_kind: "agent" }],
    total: 1,
  })),
}));
vi.mock("@/api/sessions", () => ({
  getSession: vi.fn(async (id: string) => ({ id, name: "Trend", source_format: "pts", source_text: "strategy text", origin_path: null })),
  updateSessionSource: vi.fn(async () => ({})),
}));
vi.mock("@/stores/runCache", () => ({
  getRunCached: vi.fn(async (_s: string, id: string) => ({ id, session_id: "s1", run_number: 2 })),
}));
vi.mock("@/components/results/OverviewTab", () => ({ default: ({ run }: { run: { id: string } }) => <div>overview of {run.id}</div> }));
vi.mock("@/components/results/MonthlyTab", () => ({ default: () => <div>monthly</div> }));
vi.mock("@/utils/metricRegistry", () => ({ useMetricRegistry: () => ({}), metricMeta: () => ({ format: String }) }));

import PhoneShell from "../PhoneShell";
import * as runsApi from "@/api/runs";
import * as sessionsApi from "@/api/sessions";

const sessions = [{ id: "s1", name: "Trend", workspace_id: 0, run_count: 2 } as never];

describe("PhoneShell", () => {
  beforeEach(() => window.history.replaceState(null, "", "/"));

  it("walks Scripts → Results (latest run) → Runs → Script with the bottom bar", async () => {
    const select = vi.fn();
    render(<PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={select} />);
    fireEvent.click(screen.getByRole("button", { name: /Trend/ }));
    expect(select).toHaveBeenCalledWith("s1");
    expect(await screen.findByText("overview of r2")).toBeTruthy();
    expect(window.location.search).toBe("?session=s1&run=r2&tab=overview");

    fireEvent.click(screen.getByTestId("phone-tab-runs"));
    expect(await screen.findByText("agent")).toBeTruthy();
    fireEvent.click(screen.getByTestId("phone-tab-script"));
    expect(await screen.findByText("strategy text")).toBeTruthy();
  });

  it("opens what an agent or a link opens", async () => {
    render(<PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={vi.fn()} />);
    window.dispatchEvent(new CustomEvent("photondesk:open-session", { detail: { sessionId: "s1", runId: "r1" } }));
    await waitFor(() => expect(screen.getByTestId("phone-tab-results").getAttribute("aria-current")).toBe("page"));
    expect(await screen.findByText("overview of r1")).toBeTruthy();
  });

  it("picks the workspace above the script list (G4)", () => {
    const change = vi.fn();
    render(
      <PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={vi.fn()}
        workspaceNames={["W1", "W2", "W3", "W4"]} activeWorkspace={0} onWorkspaceChange={change} />,
    );
    expect(screen.getByTestId("phone-tab-files").textContent).toBe("Scripts");
    fireEvent.change(screen.getByTestId("phone-workspace"), { target: { value: "2" } });
    expect(change).toHaveBeenCalledWith(2);
  });

  it("Test saves the text, starts an RTS Test and opens Results when it ends (G4)", async () => {
    vi.mocked(sessionsApi.getSession).mockResolvedValueOnce({ id: "s1", name: "Trend", source_format: "rts", source_text: "x", origin_path: null, engine_options: { core: "rust" } } as never);
    const done = vi.fn();
    window.addEventListener("photondesk:run-completed", done);
    const { rerender } = render(<PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} />);
    fireEvent.click(screen.getByTestId("phone-tab-script"));
    fireEvent.click(await screen.findByRole("button", { name: "Test" }));
    await waitFor(() => expect(runsApi.startRun).toHaveBeenCalledWith("s1", "rts_test", { engine_options: { core: "rust" } }));
    expect(sessionsApi.updateSessionSource).toHaveBeenCalledWith("s1", { source_text: "Strategy: T\n", source_format: "rts" });
    await waitFor(() => expect(screen.getByTestId("phone-tab-results").getAttribute("aria-current")).toBe("page"));
    expect(screen.getByTestId("phone-test-status").textContent).toContain("Testing");
    progress.value = { ...progress.value, done: true, percent: 100 };
    rerender(<PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} />);
    await waitFor(() => expect(done).toHaveBeenCalled());
    expect(screen.queryByTestId("phone-test-status")).toBeNull();
    window.removeEventListener("photondesk:run-completed", done);
    progress.value = { ...progress.value, done: false, percent: 0 };
  });
});
