import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import RunList, { runBatch, type RunListEntry } from "../RunList";

const run = (n: number, sweepId?: string): RunListEntry => ({
  runId: `r${n}`,
  sessionId: "s1",
  runNumber: n,
  status: "completed",
  batch: runBatch({ sweep_id: sweepId ?? null }),
});

describe("RunList batches", () => {
  const entries = [run(30), run(29, "abcdef123"), run(28, "abcdef123"), run(27, "abcdef123"), run(3)];

  it("lists a sweep's runs behind one row", () => {
    render(<RunList scope="test" entries={entries} ariaLabel="Runs" />);
    expect(screen.getByRole("checkbox", { name: "Compare run 30" })).toBeTruthy();
    expect(screen.getByRole("checkbox", { name: "Compare run 3" })).toBeTruthy();
    expect(screen.queryByRole("checkbox", { name: "Compare run 29" })).toBeNull();
    expect(screen.getByText("3 runs")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Show the runs of Sweep abcdef" }));
    expect(screen.getByRole("checkbox", { name: "Compare run 29" })).toBeTruthy();
    expect(screen.getByRole("checkbox", { name: "Compare run 27" })).toBeTruthy();
  });

  it("opens the sweep's results with a click", () => {
    const listener = vi.fn();
    window.addEventListener("photondesk:open-sweep", listener);
    render(<RunList scope="test" entries={entries} ariaLabel="Runs" />);
    fireEvent.click(screen.getByRole("button", { name: "Open the results of Sweep abcdef" }));
    expect(listener).toHaveBeenCalledTimes(1);
    expect((listener.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", sweepId: "abcdef123" });
    window.removeEventListener("photondesk:open-sweep", listener);
  });

  it("keeps a manually selected run active while expanding and selecting sweep children", () => {
    render(<RunList scope="manual-selection-stability" entries={entries} ariaLabel="Runs" />);
    const manual = screen.getByRole("checkbox", { name: "Compare run 30" }) as HTMLInputElement;
    fireEvent.click(manual);
    expect(manual.checked).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Show the runs of Sweep abcdef" }));
    const child = screen.getByRole("checkbox", { name: "Compare run 29" }) as HTMLInputElement;
    fireEvent.click(child);

    expect(manual.checked).toBe(true);
    expect(child.checked).toBe(true);
  });

  it("maps an optimization run to its own batch", () => {
    expect(runBatch({ optimization_id: "opt1" })).toEqual({ kind: "optimization", id: "opt1" });
    expect(runBatch({})).toBeUndefined();
  });
});
