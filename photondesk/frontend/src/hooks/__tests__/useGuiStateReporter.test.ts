import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook } from "@testing-library/react";

const post = vi.fn((_state: unknown) => Promise.resolve());
vi.mock("@/api/agentGui", () => ({ postGuiState: (s: unknown) => post(s) }));
vi.mock("@/api/sessions", () => ({ getSession: vi.fn(async (id: string) => ({ id, origin_path: `/scripts/${id}.rts` })) }));
vi.mock("@/codemirror/guiCursor", () => ({
  getScriptCursor: (id: string | null) => (id === "s1" ? { line: 4, col: 2, selection: "Long" } : null),
}));

import { GUI_STATE_INTERVAL_MS, useGuiStateReporter } from "../useGuiStateReporter";
import { useSessionStore } from "@/stores/sessionStore";

describe("useGuiStateReporter", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    post.mockClear();
    useSessionStore.setState({ activeSessionId: "s1" });
    window.history.replaceState(null, "", "/?session=s1&run=r7&tab=trades&period=1y");
  });
  afterEach(() => {
    vi.useRealTimers();
    window.history.replaceState(null, "", "/");
  });

  it("posts what the window shows, then only changes", async () => {
    renderHook(() => useGuiStateReporter());
    await vi.advanceTimersByTimeAsync(GUI_STATE_INTERVAL_MS);
    await vi.advanceTimersByTimeAsync(GUI_STATE_INTERVAL_MS); // the script path has arrived
    expect(post).toHaveBeenLastCalledWith({
      session_id: "s1", path: "/scripts/s1.rts", line: 4, col: 2, selection: "Long",
      run_id: "r7", tab: "trades", period: "1y",
    });
    const calls = post.mock.calls.length;
    await vi.advanceTimersByTimeAsync(GUI_STATE_INTERVAL_MS * 3);
    expect(post).toHaveBeenCalledTimes(calls);
    window.history.replaceState(null, "", "/?session=s1&run=r7&tab=overview");
    await vi.advanceTimersByTimeAsync(GUI_STATE_INTERVAL_MS);
    expect(post).toHaveBeenLastCalledWith(expect.objectContaining({ tab: "overview", period: null }));
  });
});
