import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook } from "@testing-library/react";

const fetchSessions = vi.fn();
let onMessage: ((data: Record<string, unknown>) => boolean) | null = null;
const stop = vi.fn();
vi.mock("@/api/ws", () => ({
  openProgressSocket: (path: string, cb: (data: Record<string, unknown>) => boolean) => {
    expect(path).toBe("/ws/events");
    onMessage = cb;
    return stop;
  },
}));

import { useRunAnnouncements } from "../useRunAnnouncements";
import { useSessionStore } from "@/stores/sessionStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";

describe("useRunAnnouncements", () => {
  const completed = vi.fn();
  beforeEach(() => {
    fetchSessions.mockReset();
    completed.mockReset();
    useSessionStore.setState({ sessions: [{ id: "known" } as never], fetchSessions });
    useWorkspaceStore.setState({ activeIndex: 2 });
    window.addEventListener("photondesk:run-completed", completed);
  });
  afterEach(() => window.removeEventListener("photondesk:run-completed", completed));

  it("listens for the window's life and closes the socket on unmount", () => {
    const { unmount } = renderHook(() => useRunAnnouncements());
    expect(onMessage!({ type: "run_finished", run_id: "r", session_id: "s", status: "completed", source_kind: "agent" })).toBe(false);
    unmount();
    expect(stop).toHaveBeenCalled();
  });

  it("an agent run in a new portfolio refreshes the portfolio list; a known one does not", () => {
    renderHook(() => useRunAnnouncements());
    onMessage!({ type: "run_created", run_id: "r1", session_id: "known", status: "queued", source_kind: "agent" });
    expect(fetchSessions).not.toHaveBeenCalled();
    onMessage!({ type: "run_created", run_id: "r2", session_id: "new", status: "queued", source_kind: "agent" });
    expect(fetchSessions).toHaveBeenCalledWith({ workspace_id: 2 });
  });

  it("a finished agent run becomes photondesk:run-completed for its portfolio tab and the run browser", () => {
    renderHook(() => useRunAnnouncements());
    onMessage!({ type: "run_finished", run_id: "r2", session_id: "s1", status: "completed", source_kind: "agent" });
    expect((completed.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", runId: "r2" });
  });

  it("ignores runs a Desk window started itself (their own socket reports them)", () => {
    renderHook(() => useRunAnnouncements());
    onMessage!({ type: "run_finished", run_id: "r3", session_id: "s1", status: "completed", source_kind: "session" });
    onMessage!({ type: "run_created", run_id: "r4", session_id: "new", status: "queued", source_kind: null });
    expect(completed).not.toHaveBeenCalled();
    expect(fetchSessions).not.toHaveBeenCalled();
  });
});
