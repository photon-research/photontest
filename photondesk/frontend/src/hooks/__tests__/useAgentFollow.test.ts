import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook } from "@testing-library/react";

const upload = vi.fn(() => Promise.resolve());
vi.mock("@/api/agentGui", () => ({ uploadSnapshot: (...a: unknown[]) => upload(...(a as [])) }));
vi.mock("@/api/sessions", () => ({
  getSession: vi.fn(async (id: string) => ({ id, name: "Trend", workspace_id: 0 })),
}));
vi.mock("@/stores/runCache", () => ({
  getRunCached: vi.fn(async (_s: string, id: string) => ({ id, run_number: 3, created_at: "2026-11-14T10:00:00", equity_series: null })),
}));
vi.mock("@/utils/runSnapshot", () => ({ renderRunSnapshot: vi.fn(async () => "UE5H") }));

import { SNAPSHOT_WINDOW_KEY, useAgentFollow } from "../useAgentFollow";
import { DESK_EVENT, RESULTS_VIEW_EVENT, useAgentFollowStore } from "@/stores/agentFollowStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import { useSessionStore } from "@/stores/sessionStore";

const send = (detail: Record<string, unknown>) => window.dispatchEvent(new CustomEvent(DESK_EVENT, { detail }));
const request = { type: "agent_open", session_id: "s1", name: "Trend", workspace_id: 0, run_id: "r1", line: null, col: null, tab: "trades" };

describe("useAgentFollow", () => {
  const opened = vi.fn();
  const resultsView = vi.fn();
  beforeEach(() => {
    opened.mockReset();
    resultsView.mockReset();
    upload.mockClear();
    useAgentFollowStore.setState({ follow: false, prompt: null });
    window.localStorage.removeItem(SNAPSHOT_WINDOW_KEY);
    useResultsViewStore.setState({ pending: null });
    useSessionStore.setState({ sessions: [{ id: "s1" } as never] });
    window.addEventListener("photondesk:open-session", opened);
    window.addEventListener(RESULTS_VIEW_EVENT, resultsView);
  });
  afterEach(() => {
    window.removeEventListener("photondesk:open-session", opened);
    window.removeEventListener(RESULTS_VIEW_EVENT, resultsView);
  });

  it("with Follow off, an open request waits as a prompt", () => {
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    send(request);
    expect(opened).not.toHaveBeenCalled();
    expect(useAgentFollowStore.getState().prompt?.run_id).toBe("r1");
  });

  it("with Follow on, it opens the run on the asked tab", async () => {
    useAgentFollowStore.setState({ follow: true });
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    send(request);
    await vi.waitFor(() => expect(opened).toHaveBeenCalled());
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toMatchObject({ sessionId: "s1", runId: "r1" });
    expect(useResultsViewStore.getState().pending).toEqual({ sessionId: "s1", runId: "r1", tab: "trades", period: null });
    expect(resultsView).toHaveBeenCalled();
  });

  it("refreshes the portfolio list before opening a portfolio the agent just made", async () => {
    const fetchSessions = vi.fn(async () => { useSessionStore.setState({ sessions: [{ id: "new" } as never] }); });
    useSessionStore.setState({ sessions: [], fetchSessions } as never);
    useAgentFollowStore.setState({ follow: true });
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    send({ ...request, session_id: "new", run_id: null, tab: null, line: 3 });
    await vi.waitFor(() => expect(opened).toHaveBeenCalled());
    expect(fetchSessions).toHaveBeenCalledWith({ workspace_id: 0 });
  });

  it("switches to the portfolio's workspace first, then opens when it is ready", async () => {
    useAgentFollowStore.setState({ follow: true });
    const switchWorkspace = vi.fn();
    const raf = vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => { cb(0); return 0; });
    const { rerender } = renderHook((p) => useAgentFollow(p), {
      initialProps: { ready: true, activeWorkspace: 0, switchWorkspace },
    });
    send({ ...request, workspace_id: 2 });
    expect(switchWorkspace).toHaveBeenCalledWith(2);
    expect(opened).not.toHaveBeenCalled();
    rerender({ ready: false, activeWorkspace: 2, switchWorkspace });
    expect(opened).not.toHaveBeenCalled();
    rerender({ ready: true, activeWorkspace: 2, switchWorkspace });
    await vi.waitFor(() => expect(opened).toHaveBeenCalledTimes(1));
    raf.mockRestore();
  });

  it("answers a snapshot request whatever the switch says", async () => {
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    send({ type: "agent_snapshot_request", request_id: "q1", run_id: "r1", session_id: "s1" });
    await vi.waitFor(() => expect(upload).toHaveBeenCalledWith("q1", "UE5H"));
    expect(opened).not.toHaveBeenCalled();
  });

  it("with several windows open, only the one focused last draws the snapshot", async () => {
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    window.localStorage.setItem(SNAPSHOT_WINDOW_KEY, "another-window");
    send({ type: "agent_snapshot_request", request_id: "q2", run_id: "r1", session_id: "s1" });
    await new Promise((r) => setTimeout(r, 0));
    expect(upload).not.toHaveBeenCalled();
    window.dispatchEvent(new Event("focus"));
    expect(window.localStorage.getItem(SNAPSHOT_WINDOW_KEY)).not.toBe("another-window");
    send({ type: "agent_snapshot_request", request_id: "q3", run_id: "r1", session_id: "s1" });
    await vi.waitFor(() => expect(upload).toHaveBeenCalledWith("q3", "UE5H"));
    // Closing the window gives the role up, so another window can draw.
    window.dispatchEvent(new Event("pagehide"));
    expect(window.localStorage.getItem(SNAPSHOT_WINDOW_KEY)).toBeNull();
  });

  it("with Follow on, a finished agent run opens at that run; other runs do not", async () => {
    useAgentFollowStore.setState({ follow: true });
    renderHook(() => useAgentFollow({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    send({ type: "run_finished", run_id: "r9", session_id: "s1", status: "completed", source_kind: "desk" });
    send({ type: "run_finished", run_id: "r9", session_id: "s1", status: "completed", source_kind: "agent" });
    await vi.waitFor(() => expect(opened).toHaveBeenCalledTimes(1));
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toMatchObject({ sessionId: "s1", runId: "r9" });
  });
});
