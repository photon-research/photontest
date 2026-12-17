import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";

const { checkHealth, listDaemons, getDaemonStatus } = vi.hoisted(() => ({
  checkHealth: vi.fn(),
  listDaemons: vi.fn(),
  getDaemonStatus: vi.fn(),
}));
vi.mock("@/api/client", () => ({ checkHealth }));
vi.mock("@/api/live", () => ({ listDaemons, getDaemonStatus }));

import { useLiveAnswers } from "../useLiveAnswers";

describe("useLiveAnswers", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    listDaemons.mockResolvedValue([{ name: "main", url: "http://d", photonoms: false }]);
    getDaemonStatus.mockResolvedValue({ available: true });
  });

  it("does not probe live routes the backend does not serve", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: false });
    const { result } = renderHook(() => useLiveAnswers(true));
    await waitFor(() => expect(checkHealth).toHaveBeenCalled());
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(checkHealth).toHaveBeenCalledTimes(2));
    expect(listDaemons).not.toHaveBeenCalled();
    expect(result.current).toBe(false);
  });

  it("asks the daemons when live routes are served", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: true });
    const { result } = renderHook(() => useLiveAnswers(true));
    await waitFor(() => expect(result.current).toBe(true));
    expect(listDaemons).toHaveBeenCalled();
  });
});
