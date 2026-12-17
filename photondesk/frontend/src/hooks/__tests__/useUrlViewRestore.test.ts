import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";

const getSession = vi.fn();
vi.mock("@/api/sessions", () => ({ getSession: (...a: unknown[]) => getSession(...a) }));

import { useUrlViewRestore } from "../useUrlViewRestore";
import { useResultsViewStore } from "@/stores/resultsViewStore";

describe("useUrlViewRestore (G5)", () => {
  beforeEach(() => {
    getSession.mockReset();
    useResultsViewStore.setState({ pending: { sessionId: "s1", runId: "r2", tab: "trades" } });
  });

  it("waits for the layout, switches to the portfolio's workspace, then opens it on the linked run", async () => {
    getSession.mockResolvedValue({ id: "s1", name: "Trend", workspace_id: 2 });
    const opened = vi.fn();
    window.addEventListener("photondesk:open-session", opened);
    const switchWorkspace = vi.fn();
    const { rerender } = renderHook((p) => useUrlViewRestore(p), {
      initialProps: { ready: false, activeWorkspace: 0, switchWorkspace },
    });
    expect(getSession).not.toHaveBeenCalled();
    rerender({ ready: true, activeWorkspace: 0, switchWorkspace });
    await waitFor(() => expect(switchWorkspace).toHaveBeenCalledWith(2));
    expect(opened).not.toHaveBeenCalled();
    rerender({ ready: false, activeWorkspace: 2, switchWorkspace });
    rerender({ ready: true, activeWorkspace: 2, switchWorkspace });
    await waitFor(() => expect(opened).toHaveBeenCalledTimes(1));
    window.removeEventListener("photondesk:open-session", opened);
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", name: "Trend", runId: "r2" });
    expect(getSession).toHaveBeenCalledTimes(1);
  });

  it("does nothing without a link", () => {
    useResultsViewStore.setState({ pending: null });
    renderHook(() => useUrlViewRestore({ ready: true, activeWorkspace: 0, switchWorkspace: vi.fn() }));
    expect(getSession).not.toHaveBeenCalled();
  });
});
