import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const api = vi.hoisted(() => ({ restoreRunVersion: vi.fn() }));
vi.mock("@/api/runHistory", () => api);

import { restoreVersion, useRunHistoryStore } from "../runHistoryStore";

describe("runHistoryStore", () => {
  let opened = vi.fn((_event: Event) => {});
  beforeEach(() => {
    vi.useFakeTimers();
    useRunHistoryStore.setState({ diff: null, viewRequest: null });
    opened = vi.fn((_event: Event) => {});
    window.addEventListener("photondesk:open-session", opened as EventListener);
  });
  afterEach(() => {
    window.removeEventListener("photondesk:open-session", opened as EventListener);
    vi.useRealTimers();
  });

  it("opens and closes a diff", () => {
    useRunHistoryStore.getState().openDiff("a", "b");
    expect(useRunHistoryStore.getState().diff).toEqual({ a: "a", b: "b" });
    useRunHistoryStore.getState().closeDiff();
    expect(useRunHistoryStore.getState().diff).toBeNull();
  });

  it("a mounted portfolio tab takes a view request without re-opening the tab", () => {
    useRunHistoryStore.getState().viewSource({ sessionId: "s1", runId: "r1" }, "Book");
    expect(useRunHistoryStore.getState().takeViewRequest("s2")).toBeNull();
    expect(useRunHistoryStore.getState().takeViewRequest("s1")).toEqual({ sessionId: "s1", runId: "r1" });
    vi.advanceTimersByTime(100);
    expect(opened).not.toHaveBeenCalled();
  });

  it("opens the portfolio's tab when no mounted tab took the request", () => {
    useRunHistoryStore.getState().viewSource({ sessionId: "s1", runId: "r1" }, "Book");
    vi.advanceTimersByTime(100);
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", name: "Book" });
    expect(useRunHistoryStore.getState().viewRequest).toEqual({ sessionId: "s1", runId: "r1" }); // waits for the tab
  });

  it("restoreVersion restores through the API and tells open tabs", async () => {
    api.restoreRunVersion.mockResolvedValue({});
    const restored = vi.fn((_event: Event) => {});
    window.addEventListener("photondesk:session-restored", restored as EventListener);
    await restoreVersion({ sessionId: "s1", runId: "r1" });
    expect(api.restoreRunVersion).toHaveBeenCalledWith("r1");
    expect((restored.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", runId: "r1" });
    window.removeEventListener("photondesk:session-restored", restored as EventListener);
  });
});
