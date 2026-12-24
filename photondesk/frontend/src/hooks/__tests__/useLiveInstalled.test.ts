import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";

const checkHealth = vi.hoisted(() => vi.fn());
vi.mock("@/api/client", () => ({ checkHealth }));

import { useLiveInstalled } from "../useLiveInstalled";

describe("useLiveInstalled", () => {
  beforeEach(() => vi.clearAllMocks());

  it("is false in a copy without the live part", async () => {
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: false });
    const { result } = renderHook(() => useLiveInstalled(true));
    await waitFor(() => expect(checkHealth).toHaveBeenCalled());
    expect(result.current).toBe(false);
  });

  it("is true with the live part, and asks again on focus while the app's backend starts", async () => {
    checkHealth.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: true });
    const { result } = renderHook(() => useLiveInstalled(true));
    await waitFor(() => expect(checkHealth).toHaveBeenCalledTimes(1));
    expect(result.current).toBe(false);
    window.dispatchEvent(new Event("focus"));
    await waitFor(() => expect(result.current).toBe(true));
  });
});
