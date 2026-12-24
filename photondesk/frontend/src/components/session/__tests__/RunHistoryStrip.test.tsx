import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import RunHistoryStrip from "../RunHistoryStrip";
import type { RunSummary } from "@/types/run";

const RUNS: RunSummary[] = [
  {
    id: "r1",
    session_id: "s1",
    run_number: 1,
    status: "completed",
    sharpe: 1.2,
    error_message: null,
    created_at: "2026-01-01",
    duration_ms: 1000,
    warning_count: 2,
  },
  {
    id: "r2",
    session_id: "s1",
    run_number: 2,
    status: "completed",
    sharpe: 0.8,
    error_message: null,
    created_at: "2026-01-02",
    duration_ms: 1500,
    warning_count: 0,
  },
  {
    id: "r3",
    session_id: "s1",
    run_number: 3,
    status: "failed",
    sharpe: null,
    error_message: "Error",
    created_at: "2026-01-03",
    duration_ms: 500,
    warning_count: 1,
  },
];

function clickRunButton(runNumber: string, options?: { shiftKey?: boolean }) {
  const span = screen.getByText(runNumber);
  const button = span.closest("button");
  if (!button) throw new Error(`No button found for ${runNumber}`);
  fireEvent.click(button, options);
}

describe("RunHistoryStrip", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("click selects active run without toggling compare", () => {
    const onSelect = vi.fn();
    render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
    clickRunButton("#2");
    expect(onSelect).toHaveBeenCalledWith("r2");
    expect(screen.getByText(/Compare.*\(0\)/)).toBeTruthy();
  });

  it("shift+click toggles compare selection without changing active run", () => {
    const onSelect = vi.fn();
    render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
    clickRunButton("#1", { shiftKey: true });
    clickRunButton("#2", { shiftKey: true });
    expect(screen.getByText(/Compare.*\(2\)/)).toBeTruthy();
    expect(onSelect).not.toHaveBeenCalled();
  });

  it("cannot shift+click a failed run into compare selection", () => {
    const onSelect = vi.fn();
    render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
    clickRunButton("#3", { shiftKey: true });
    expect(screen.getByText(/Compare.*\(0\)/)).toBeTruthy();
  });

  it("renders run pills", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    expect(screen.getByText("#1")).toBeTruthy();
    expect(screen.getByText("#2")).toBeTruthy();
    expect(screen.getByText("#3")).toBeTruthy();
  });

  it("shows sharpe value in pill", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    expect(screen.getByText(/1\.20/)).toBeTruthy();
    expect(screen.getByText(/0\.80/)).toBeTruthy();
  });

  it("highlights active run", () => {
    const { container } = render(
      <RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />,
    );
    const activePill = container.querySelector("[data-run-id='r2']");
    expect(activePill?.className).toContain("ring");
  });

  it("calls onSelectRun when pill clicked", () => {
    const onSelect = vi.fn();
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={onSelect} />);
    fireEvent.click(screen.getByText("#1"));
    expect(onSelect).toHaveBeenCalledWith("r1");
  });

  it("lets the user select two runs and trigger compare explicitly", () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    const onSelect = vi.fn();
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={onSelect} />);

    const compareButton = screen.getByRole("button", { name: /compare \(\d+\)/i });
    expect(compareButton.getAttribute("disabled")).toBe("");

    clickRunButton("#1", { shiftKey: true });
    clickRunButton("#2", { shiftKey: true });

    expect(compareButton.getAttribute("disabled")).toBe(null);
    fireEvent.click(compareButton);

    expect(dispatchSpy).toHaveBeenCalled();
    const event = dispatchSpy.mock.calls.find(
      ([value]) => value instanceof CustomEvent && value.type === "photondesk:compare-runs",
    )?.[0] as CustomEvent<{ sessionId: string; selectedRunIds: string[] }>;
    expect(event.detail).toEqual({
      sessionId: "s1",
      selectedRunIds: ["r1", "r2"],
    });
  });

  it("does not include failed runs in compare selection", () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);

    clickRunButton("#1", { shiftKey: true });
    clickRunButton("#3", { shiftKey: true });

    const compareButton = screen.getByRole("button", { name: /compare \(\d+\)/i });
    expect(compareButton.getAttribute("disabled")).toBe("");

    fireEvent.click(compareButton);
    expect(
      dispatchSpy.mock.calls.some(
        ([value]) => value instanceof CustomEvent && value.type === "photondesk:compare-runs",
      ),
    ).toBe(false);
  });

  it("All button selects all completed runs for compare", () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "All" }));
    expect(screen.getByText(/Compare.*\(2\)/)).toBeTruthy();
    const compareButton = screen.getByRole("button", { name: /compare \(\d+\)/i });
    fireEvent.click(compareButton);
    const event = dispatchSpy.mock.calls.find(
      ([v]) => v instanceof CustomEvent && v.type === "photondesk:compare-runs",
    )?.[0] as CustomEvent<{ selectedRunIds: string[] }>;
    expect(event.detail.selectedRunIds).toEqual(["r1", "r2"]);
  });

  it("All button toggles to None when all selected", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "All" }));
    expect(screen.getByRole("button", { name: "None" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "None" }));
    expect(screen.getByText(/Compare.*\(0\)/)).toBeTruthy();
  });

  it("hides entirely when no runs", () => {
    const { container } = render(<RunHistoryStrip runs={[]} activeRunId={null} onSelectRun={() => {}} />);
    expect(container.innerHTML).toBe("");
  });

  it("shows shift hint when no compare selection", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={() => {}} />);
    expect(screen.getByText("Shift+click to compare")).toBeTruthy();
  });

  it("shows warning badge on runs with warnings", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    // L6: warning marker is a lucide icon + count, labelled via title.
    expect(screen.getByTitle("2 warnings")).toBeTruthy();
  });

  it("hides warning badge on failed runs", () => {
    render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={() => {}} />);
    expect(screen.queryByTitle("1 warning")).toBeNull();
  });

  describe("keyboard cycling", () => {
    function getStrip(): HTMLElement {
      const strip = document.querySelector("[data-testid='run-history-strip']");
      if (!strip) throw new Error("no run-history strip");
      return strip as HTMLElement;
    }

    it("strip is focusable and exposes a listbox role", () => {
      render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={() => {}} />);
      const strip = getStrip();
      expect(strip.getAttribute("tabindex")).toBe("0");
      expect(strip.getAttribute("role")).toBe("listbox");
    });

    it("ArrowRight selects the next run", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "ArrowRight" });
      expect(onSelect).toHaveBeenCalledWith("r2");
    });

    it("ArrowLeft selects the previous run", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "ArrowLeft" });
      expect(onSelect).toHaveBeenCalledWith("r1");
    });

    it("j/k cycle next/previous like the rest of the app", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r2" onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "j" });
      expect(onSelect).toHaveBeenLastCalledWith("r3");
      fireEvent.keyDown(getStrip(), { key: "k" });
      expect(onSelect).toHaveBeenLastCalledWith("r1");
    });

    it("clamps at the last run (no wrap past the end)", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r3" onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "ArrowRight" });
      expect(onSelect).not.toHaveBeenCalled();
    });

    it("clamps at the first run (no wrap before the start)", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "ArrowLeft" });
      expect(onSelect).not.toHaveBeenCalled();
    });

    it("with no active run, ArrowRight selects the first run", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId={null} onSelectRun={onSelect} />);
      fireEvent.keyDown(getStrip(), { key: "ArrowRight" });
      expect(onSelect).toHaveBeenCalledWith("r1");
    });

    it("ignores arrow keys originating from form controls inside the strip", () => {
      const onSelect = vi.fn();
      render(<RunHistoryStrip runs={RUNS} activeRunId="r1" onSelectRun={onSelect} />);
      const strip = getStrip();
      const input = document.createElement("input");
      strip.appendChild(input);
      fireEvent.keyDown(input, { key: "ArrowRight" });
      expect(onSelect).not.toHaveBeenCalled();
    });
  });

  it("badges the pinned baseline and puts the headline numbers in the tooltip", () => {
    const runs = [{ ...RUNS[0], tags: ["baseline"], cagr: 0.1, max_dd: 8, trades: 12 }, RUNS[1]];
    render(<RunHistoryStrip runs={runs} activeRunId="r2" onSelectRun={vi.fn()} />);
    const badges = screen.getAllByTestId("strip-baseline-badge");
    expect(badges).toHaveLength(1);
    const chip = badges[0].closest("button");
    expect(chip?.getAttribute("data-run-id")).toBe("r1");
    expect(chip?.getAttribute("title")).toContain("Run #1 (baseline)");
    expect(chip?.getAttribute("title")).toContain("10.0% per year · worst fall 8.0% · Sharpe 1.20 · 12 trades");
  });

  it("marks a run an agent submitted", () => {
    render(<RunHistoryStrip runs={[{ ...RUNS[0], source_kind: "agent" }, RUNS[1]]} activeRunId="r2" onSelectRun={vi.fn()} />);
    const badges = screen.getAllByTestId("strip-agent-badge");
    expect(badges).toHaveLength(1);
    expect(badges[0].closest("button")?.getAttribute("data-run-id")).toBe("r1");
  });
});
