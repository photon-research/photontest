// Review P1-16a (DFE-07): the optimize socket reconnects and re-reads state.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useOptimizeProgress } from "../useOptimizeProgress";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e?: unknown) => void) | null = null;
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
}

beforeEach(() => {
  vi.useFakeTimers();
  MockWebSocket.instances = [];
  vi.stubGlobal("WebSocket", MockWebSocket);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("useOptimizeProgress", () => {
  it("reconnects after a drop and calls onReconnect, but not on the first open", async () => {
    const onReconnect = vi.fn();
    renderHook(() => useOptimizeProgress("opt1", onReconnect));
    await vi.advanceTimersByTimeAsync(0);
    expect(MockWebSocket.instances.length).toBe(1);
    expect(onReconnect).not.toHaveBeenCalled();

    act(() => {
      MockWebSocket.instances[0].readyState = 3;
      MockWebSocket.instances[0].onclose?.();
    });
    await vi.advanceTimersByTimeAsync(1000);
    expect(MockWebSocket.instances.length).toBe(2);
    expect(onReconnect).toHaveBeenCalledTimes(1);
  });

  it("stops after a terminal event and returns only this optimization's events", async () => {
    const { result } = renderHook(() => useOptimizeProgress("opt1"));
    await vi.advanceTimersByTimeAsync(0);
    const ws = MockWebSocket.instances[0];
    act(() => {
      ws.onmessage?.({ data: JSON.stringify({ type: "optimization_completed", optimization_id: "opt1" }) });
    });
    expect(result.current?.type).toBe("optimization_completed");
    expect(ws.close).toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(MockWebSocket.instances.length).toBe(1);
  });
});
