import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { NUMBERS, sweepDetail } from "./fixtures";
import type { RunResult } from "@/types/run";

const api = vi.hoisted(() => ({
  listScriptNumbers: vi.fn(),
  listSessionSweeps: vi.fn(),
  getScriptJob: vi.fn(),
  startScriptSweep: vi.fn(),
  startAloneRuns: vi.fn(),
}));
vi.mock("@/api/scriptSweeps", () => api);
const socket = vi.hoisted(() => ({ onMessage: null as null | ((d: Record<string, unknown>) => boolean), path: "" }));
vi.mock("@/api/ws", () => ({
  openProgressSocket: (path: string, onMessage: (d: Record<string, unknown>) => boolean) => {
    socket.path = path;
    socket.onMessage = onMessage;
    return () => { socket.onMessage = null; };
  },
}));

import RobustnessTab from "../RobustnessTab";
import { useScriptJobStore } from "@/stores/scriptJobStore";

const RUN = { id: "r1", session_id: "s1", run_number: 3, status: "completed", kind: "rts_test", metrics: { CAGR: 0.2 },
  equity_series: { dates: ["2024-01-02"], curves: { Combined: [100000] } } } as unknown as RunResult;

const summary = (id: string, status = "completed", kind = "script") => ({
  id, session_id: "s1", status, total_runs: 4, completed_runs: 3, failed_runs: 1, created_at: "2026-11-14T05:00:00Z", updated_at: "2026-11-14T05:01:00Z", kind,
});

beforeEach(() => {
  useScriptJobStore.setState({ numbers: {}, numbersError: {}, jobs: {}, details: {}, progress: {} });
  api.listScriptNumbers.mockResolvedValue(NUMBERS);
});

describe("RobustnessTab", () => {
  it("opens the form when the script has no sweep, starts one and follows its progress to the results", async () => {
    api.listSessionSweeps.mockResolvedValueOnce([summary("p1", "completed", "alone")]);
    render(<RobustnessTab run={RUN} sessionId="s1" />);
    await screen.findByLabelText("Vary data · fast");
    fireEvent.click(screen.getByLabelText("Vary data · fast"));
    api.startScriptSweep.mockResolvedValue({ id: "sw1" });
    api.listSessionSweeps.mockResolvedValue([summary("sw1", "running")]);
    api.getScriptJob.mockResolvedValueOnce(sweepDetail({ status: "running", completed_runs: 0, failed_runs: 0 }, null));
    fireEvent.click(screen.getByTestId("sweep-start"));
    await waitFor(() => expect(api.startScriptSweep).toHaveBeenCalledWith("s1", expect.objectContaining({ numbers: ["data.fast@10:17"], mode: "random" })));
    await screen.findByText("0 of 4 variants finished");
    await waitFor(() => expect(socket.path).toBe("/ws/sweeps/sw1"));
    socket.onMessage!({ type: "run_completed", sweep_id: "sw1", total_runs: 4 });
    await screen.findByText("1 of 4 variants finished");
    api.getScriptJob.mockResolvedValue(sweepDetail());
    socket.onMessage!({ type: "sweep_completed", sweep_id: "sw1", status: "partial" });
    await screen.findByTestId("sweep-results");
    expect(screen.queryByTestId("job-progress")).toBeNull();
  });

  it("shows the newest earlier sweep and switches with the picker", async () => {
    api.listSessionSweeps.mockResolvedValue([summary("sw2"), summary("sw1")]);
    api.getScriptJob.mockImplementation(async (_s: string, id: string) => sweepDetail({ id }));
    render(<RobustnessTab run={RUN} sessionId="s1" />);
    await screen.findByTestId("sweep-results");
    expect(api.getScriptJob).toHaveBeenCalledWith("s1", "sw2");
    expect(screen.queryByTestId("sweep-form")).toBeNull();
    fireEvent.change(screen.getByLabelText("Earlier sweeps"), { target: { value: "sw1" } });
    await waitFor(() => expect(api.getScriptJob).toHaveBeenCalledWith("s1", "sw1"));
    fireEvent.click(screen.getByRole("button", { name: "New sweep" }));
    expect(screen.getByTestId("sweep-form")).toBeTruthy();
  });

  it("asks the editor to show a number", async () => {
    api.listSessionSweeps.mockResolvedValue([]);
    const seen = vi.fn();
    window.addEventListener("photondesk:rts-jump", (e) => seen((e as CustomEvent).detail));
    render(<RobustnessTab run={RUN} sessionId="s1" />);
    fireEvent.click((await screen.findAllByRole("button", { name: "line 10" }))[0]);
    expect(seen).toHaveBeenCalledWith({ sessionId: "s1", line: 10, col: 17, end_line: 10, end_col: 19 });
  });
});
