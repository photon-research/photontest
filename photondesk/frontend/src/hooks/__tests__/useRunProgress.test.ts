import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useRunProgress } from "../useRunProgress";

const getRun = vi.fn();
vi.mock("@/api/runs", () => ({ getRun: (...args: unknown[]) => getRun(...args) }));

// Mock WebSocket
class MockWebSocket {
  static instances: MockWebSocket[] = [];
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e?: unknown) => void) | null = null;
  onerror: ((e: unknown) => void) | null = null;
  readyState = 0;
  close = vi.fn(() => {
    this.readyState = 3;
  });
  send = vi.fn();

  constructor(public url: string) {
    MockWebSocket.instances.push(this);
    setTimeout(() => {
      this.readyState = 1;
      this.onopen?.();
    }, 0);
  }

  /** Simulate the server/network dropping the socket. */
  simulateClose() {
    this.readyState = 3;
    this.onclose?.({ code: 1006 });
  }
}

beforeEach(() => {
  MockWebSocket.instances = [];
  vi.stubGlobal("WebSocket", MockWebSocket);
});

describe("useRunProgress", () => {
  it("returns null progress when no run is active", () => {
    const { result } = renderHook(() => useRunProgress(null, "s1"));
    expect(result.current.phase).toBeNull();
    expect(result.current.percent).toBe(0);
  });

  it("connects to WebSocket when runId is provided", async () => {
    renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    expect(MockWebSocket.instances[0].url).toContain("/ws/runs/run-123");
  });

  it("updates progress from WebSocket events", async () => {
    const { result } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];

    act(() => {
      ws.onmessage?.({ data: JSON.stringify({ type: "progress", phase: "backtest", percent: 50 }) });
    });

    expect(result.current.phase).toBe("backtest");
    expect(result.current.percent).toBe(50);
  });

  it("marks done on completed event", async () => {
    const { result } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];

    act(() => {
      ws.onmessage?.({ data: JSON.stringify({ type: "completed", percent: 100 }) });
    });

    expect(result.current.percent).toBe(100);
    expect(result.current.done).toBe(true);
  });

  it("marks done + cancelled on cancelled event", async () => {
    const { result } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];

    act(() => {
      ws.onmessage?.({ data: JSON.stringify({ type: "cancelled", run_id: "run-123" }) });
    });

    expect(result.current.done).toBe(true);
    expect(result.current.cancelled).toBe(true);
    expect(result.current.phase).toBe("cancelled");
  });

  it("caps logs at 500 and flags truncation once the cap is exceeded (L10)", async () => {
    const { result } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];

    act(() => {
      for (let i = 0; i < 600; i++) {
        ws.onmessage?.({
          data: JSON.stringify({ type: "log", level: "info", message: `m${i}` }),
        });
      }
    });

    await vi.waitFor(() => expect(result.current.logs.length).toBe(500));
    expect(result.current.logsTruncated).toBe(true);
  });

  it("does not flag truncation when logs stay under the cap (L10)", async () => {
    const { result } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];

    act(() => {
      for (let i = 0; i < 10; i++) {
        ws.onmessage?.({
          data: JSON.stringify({ type: "log", level: "info", message: `m${i}` }),
        });
      }
    });

    await vi.waitFor(() => expect(result.current.logs.length).toBe(10));
    expect(result.current.logsTruncated).toBe(false);
  });

  it("closes WebSocket on unmount", async () => {
    const { unmount } = renderHook(() => useRunProgress("run-123", "s1"));
    await vi.waitFor(() => expect(MockWebSocket.instances.length).toBe(1));
    const ws = MockWebSocket.instances[0];
    ws.readyState = 1;

    unmount();
    expect(ws.close).toHaveBeenCalled();
  });
});

describe("useRunProgress — WS reconnect/backoff (L5)", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("reconnects with backoff after an unexpected close (no terminal event)", async () => {
    renderHook(() => useRunProgress("run-rc", "s1"));
    await vi.advanceTimersByTimeAsync(0);
    expect(MockWebSocket.instances.length).toBe(1);

    // Server drops the socket mid-run (no completed/failed/cancelled seen).
    act(() => {
      MockWebSocket.instances[0].simulateClose();
    });

    // A reconnect is scheduled on a backoff timer; advance past it.
    await vi.advanceTimersByTimeAsync(5000);
    expect(MockWebSocket.instances.length).toBe(2);
    expect(MockWebSocket.instances[1].url).toContain("/ws/runs/run-rc");
  });

  it("does NOT reconnect after a terminal (completed) event", async () => {
    renderHook(() => useRunProgress("run-done", "s1"));
    await vi.advanceTimersByTimeAsync(0);
    const ws = MockWebSocket.instances[0];

    act(() => {
      ws.onmessage?.({ data: JSON.stringify({ type: "completed", percent: 100 }) });
    });
    act(() => {
      ws.simulateClose();
    });

    await vi.advanceTimersByTimeAsync(10000);
    expect(MockWebSocket.instances.length).toBe(1); // no reconnect
  });

  it("marks orphaned terminal with restart reason and does not reconnect", async () => {
    const { result } = renderHook(() => useRunProgress("run-orphaned", "s1"));
    await vi.advanceTimersByTimeAsync(0);
    const ws = MockWebSocket.instances[0];

    act(() => {
      ws.onmessage?.({
        data: JSON.stringify({
          type: "orphaned",
          run_id: "run-orphaned",
          error: "Interrupted by application restart",
        }),
      });
    });
    act(() => {
      ws.simulateClose();
    });

    expect(result.current.done).toBe(true);
    expect(result.current.phase).toBe("orphaned");
    expect(result.current.error).toBe("Interrupted by application restart");
    await vi.advanceTimersByTimeAsync(10_000);
    expect(MockWebSocket.instances.length).toBe(1);
  });

  it("stops reconnecting after the unmount", async () => {
    const { unmount } = renderHook(() => useRunProgress("run-unmount", "s1"));
    await vi.advanceTimersByTimeAsync(0);
    expect(MockWebSocket.instances.length).toBe(1);

    unmount();
    act(() => {
      MockWebSocket.instances[0].simulateClose();
    });
    await vi.advanceTimersByTimeAsync(10000);
    expect(MockWebSocket.instances.length).toBe(1); // no reconnect after unmount
  });

  it("gives up after the max reconnect attempts when the backend never accepts", async () => {
    // Backend is down: sockets never open, they only close. A successful open
    // resets the backoff (flapping recovery), so the give-up cap only applies to
    // CONSECUTIVE failed connects. Suppress the auto-open for this scenario.
    const NeverOpen = class extends MockWebSocket {
      constructor(url: string) {
        super(url);
        // Cancel the inherited auto-open + immediately close instead.
        this.onopen = null;
        setTimeout(() => this.simulateClose(), 0);
      }
    };
    vi.stubGlobal("WebSocket", NeverOpen);
    MockWebSocket.instances = [];

    renderHook(() => useRunProgress("run-giveup", "s1"));
    // Let every scheduled reconnect fire (well past the max backoff window).
    await vi.advanceTimersByTimeAsync(120_000);

    // Bounded: initial + MAX_RECONNECT_ATTEMPTS (6) = 7 sockets, then it stops.
    expect(MockWebSocket.instances.length).toBeLessThanOrEqual(7);
    expect(MockWebSocket.instances.length).toBeGreaterThan(1);
  });

  it("falls back to polling the run after giving up, and finishes from it (DFE-02)", async () => {
    const NeverOpen = class extends MockWebSocket {
      constructor(url: string) {
        super(url);
        this.onopen = null;
        setTimeout(() => this.simulateClose(), 0);
      }
    };
    vi.stubGlobal("WebSocket", NeverOpen);
    MockWebSocket.instances = [];
    getRun.mockReset();
    getRun.mockRejectedValueOnce(new Error("503: down"));
    getRun.mockResolvedValue({ status: "failed", error_message: "engine crashed" });

    const { result } = renderHook(() => useRunProgress("run-poll", "s1"));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(120_000);
    });

    expect(getRun).toHaveBeenCalledWith("s1", "run-poll");
    expect(result.current.done).toBe(true);
    expect(result.current.error).toBe("engine crashed");
    const calls = getRun.mock.calls.length;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(getRun.mock.calls.length).toBe(calls); // stops once terminal
  });
});
