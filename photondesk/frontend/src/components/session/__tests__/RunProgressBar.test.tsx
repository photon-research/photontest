import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import RunProgressBar from "../RunProgressBar";

const BASE_PROPS = {
  phase: null as string | null,
  percent: 0,
  message: null as string | null,
  done: false,
  error: null as string | null,
  startedAt: null as number | null,
  logs: [] as { ts: number; type: "progress" | "log" | "error"; level: "info" | "warning" | "error"; message: string }[],
  logsTruncated: false,
  cancelled: false,
  logsExpanded: false,
  onToggleLogs: vi.fn(),
  warnCount: 0,
  onCancel: undefined as (() => void) | undefined,
};

describe("RunProgressBar", () => {
  it("renders nothing when not running", () => {
    const { container } = render(<RunProgressBar {...BASE_PROPS} />);
    expect(container.querySelector("[role='progressbar']")).toBeNull();
  });

  it("shows progress bar with message and percent", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="backtest" percent={50} message="Running backtest..." />);
    expect(screen.getByRole("progressbar")).toBeTruthy();
    expect(screen.getByText(/Running backtest.*50%/)).toBeTruthy();
  });

  it("shows a long message whole: why a run is slow must not need the logs", () => {
    const line = "This run uses the slower Python engine: BBMid is not in the fast engine yet. It prepares itself once now, which takes "
      + "about 5 to 15 minutes; later runs start at once.";
    render(<RunProgressBar {...BASE_PROPS} phase="rts" percent={5} message={line} warnCount={1} />);
    expect(screen.getByText((text) => text.startsWith(line)).className).not.toContain("truncate");
  });

  it("falls back to phase when no message", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="backtest" percent={50} />);
    expect(screen.getByText(/backtest 50%/)).toBeTruthy();
  });

  it("shows error state", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="failed" done={true} error="Out of memory" />);
    expect(screen.getByText(/out of memory/i)).toBeTruthy();
  });

  it("shows warning count badge", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="done" percent={100} done={true} warnCount={3} />);
    expect(screen.getByText("3 warnings")).toBeTruthy();
  });

  it("shows singular warning text", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="done" percent={100} done={true} warnCount={1} />);
    expect(screen.getByText("1 warning")).toBeTruthy();
  });

  it("shows Show Logs button when logs exist", () => {
    const toggle = vi.fn();
    render(
      <RunProgressBar
        {...BASE_PROPS}
        phase="backtest"
        percent={50}
        logs={[{ ts: 1, type: "log" as const, level: "info" as const, message: "hi" }]}
        onToggleLogs={toggle}
      />,
    );
    const btn = screen.getByText("Show Logs");
    fireEvent.click(btn);
    expect(toggle).toHaveBeenCalled();
  });

  it("shows Hide Logs when expanded", () => {
    render(
      <RunProgressBar
        {...BASE_PROPS}
        phase="backtest"
        percent={50}
        logsExpanded={true}
        logs={[{ ts: 1, type: "log" as const, level: "info" as const, message: "hi" }]}
      />,
    );
    expect(screen.getByText("Hide Logs")).toBeTruthy();
  });

  it("hides logs button when no logs", () => {
    render(<RunProgressBar {...BASE_PROPS} phase="backtest" percent={50} />);
    expect(screen.queryByText("Show Logs")).toBeNull();
    expect(screen.queryByText("Hide Logs")).toBeNull();
  });

  it("shows a Cancel button while running and calls onCancel", () => {
    const onCancel = vi.fn();
    render(
      <RunProgressBar {...BASE_PROPS} phase="backtest" percent={50} onCancel={onCancel} />,
    );
    const btn = screen.getByRole("button", { name: /cancel/i });
    fireEvent.click(btn);
    expect(onCancel).toHaveBeenCalled();
  });

  it("hides the Cancel button once done", () => {
    render(
      <RunProgressBar
        {...BASE_PROPS}
        phase="done"
        percent={100}
        done={true}
        onCancel={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: /cancel/i })).toBeNull();
  });

  it("shows cancelled state", () => {
    render(
      <RunProgressBar
        {...BASE_PROPS}
        phase="cancelled"
        done={true}
        cancelled={true}
      />,
    );
    expect(screen.getByText(/cancelled/i)).toBeTruthy();
  });
});
