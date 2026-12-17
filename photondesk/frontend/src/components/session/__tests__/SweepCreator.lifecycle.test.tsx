// Review P1-16a (DFE-00, DFE-07, DFE-17): SweepCreator with the REAL sweep store
// and progress hook; only the HTTP API and the WebSocket are faked.
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import type { SweepSummary } from "@/types/sweep";

const listSweeps = vi.fn<(sessionId: string) => Promise<SweepSummary[]>>();
vi.mock("@/api/sweeps", () => ({
  createSweep: vi.fn(),
  getSweepDetail: vi.fn(),
  cancelSweep: vi.fn(),
  listSweeps: (sessionId: string) => listSweeps(sessionId),
}));

import SweepCreator from "../SweepCreator";
import { useSweepStore } from "@/stores/sweepStore";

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
  emit(event: Record<string, unknown>) {
    this.onmessage?.({ data: JSON.stringify(event) });
  }
  drop() {
    this.readyState = 3;
    this.onclose?.({ code: 1006 });
  }
}

const sweep = (id: string, over: Partial<SweepSummary> = {}): SweepSummary => ({
  id, session_id: "s1", status: "pending", total_runs: 3, completed_runs: 0, failed_runs: 0,
  created_at: "", updated_at: "", ...over,
});

beforeEach(() => {
  vi.useFakeTimers();
  MockWebSocket.instances = [];
  vi.stubGlobal("WebSocket", MockWebSocket);
  listSweeps.mockReset();
  listSweeps.mockImplementation(async () => [sweep("sw1")]);
  useSweepStore.setState({ activeSweeps: { s1: sweep("sw1") }, sweepDetails: {} });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("SweepCreator lifecycle (real store)", () => {
  it("counts progress to N of N, ends, and lets a second sweep start without reload", async () => {
    const onComplete = vi.fn();
    render(<SweepCreator sessionId="s1" config={{}} onSweepComplete={onComplete} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    const ws = MockWebSocket.instances[0];
    expect(ws.url).toContain("/ws/sweeps/sw1");

    act(() => {
      ws.emit({ type: "sweep_started", sweep_id: "sw1", total_runs: 3 });
      ws.emit({ type: "run_completed", sweep_id: "sw1" });
      ws.emit({ type: "run_completed", sweep_id: "sw1" });
      ws.emit({ type: "run_failed", sweep_id: "sw1" });
    });
    expect(screen.getByText(/Run 3 of 3/)).toBeTruthy();
    const progressBar = screen.getByTestId("sweep-creator").querySelector(".bg-indigo-500") as HTMLElement;
    expect(progressBar.style.width).toBe("100%");

    act(() => {
      ws.emit({ type: "sweep_completed", sweep_id: "sw1", status: "partial" });
    });
    expect(screen.queryByText(/Run \d+ of/)).toBeNull();
    expect(onComplete).toHaveBeenCalledTimes(1);
    expect(onComplete).toHaveBeenCalledWith("sw1");

    // A second sweep: the previous sweep's completion must not leak into it.
    listSweeps.mockImplementation(async () => [sweep("sw2", { total_runs: 4 })]);
    act(() => {
      useSweepStore.setState({ activeSweeps: { s1: sweep("sw2", { total_runs: 4 }) } });
    });
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByText(/Run 0 of 4/)).toBeTruthy();
    expect(MockWebSocket.instances.at(-1)!.url).toContain("/ws/sweeps/sw2");
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it("reconnects after a drop and picks up a finish it missed", async () => {
    const onComplete = vi.fn();
    render(<SweepCreator sessionId="s1" config={{}} onSweepComplete={onComplete} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(screen.getByText(/Run 0 of 3/)).toBeTruthy();

    // The sweep finishes while the socket is down.
    listSweeps.mockImplementation(async () => [sweep("sw1", { status: "completed", completed_runs: 3 })]);
    act(() => MockWebSocket.instances[0].drop());
    await act(async () => { await vi.advanceTimersByTimeAsync(1000); });

    expect(MockWebSocket.instances.length).toBe(2);
    expect(screen.queryByText(/Run \d+ of/)).toBeNull();
    expect(onComplete).toHaveBeenCalledWith("sw1");
  });

  it("ignores events of another sweep", async () => {
    render(<SweepCreator sessionId="s1" config={{}} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    act(() => {
      MockWebSocket.instances[0].emit({ type: "sweep_completed", sweep_id: "old", status: "completed" });
    });
    expect(screen.getByText(/Run 0 of 3/)).toBeTruthy();
  });

  it("clears the previous event when the watched sweep id cycles through null", async () => {
    render(<SweepCreator sessionId="s1" config={{}} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    act(() => {
      MockWebSocket.instances[0].emit({
        type: "run_started", sweep_id: "sw1", params: { "strategy.period": 7 },
      });
    });
    expect(screen.getByText("Running: period=7")).toBeTruthy();

    act(() => useSweepStore.setState({ activeSweeps: { s1: sweep("sw1", { status: "completed" }) } }));
    act(() => useSweepStore.setState({ activeSweeps: { s1: sweep("sw1", { status: "running" }) } }));
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });

    expect(screen.queryByText("Running: period=7")).toBeNull();
  });
});
