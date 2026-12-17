import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const api = vi.hoisted(() => ({ getRunSourceDiff: vi.fn(), restoreRunVersion: vi.fn() }));
vi.mock("@/api/runHistory", () => api);

import SourceDiffDialog from "../SourceDiffDialog";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import type { RunSourceDiff } from "@/types/runHistory";

const run = (id: string, n: number, kind: "session" | "generated" = "session") => ({
  run_id: id, session_id: "s1", run_number: n, label: n === 5 ? "ma 30" : null,
  source_text: "", source_format: "pts", source_kind: kind, portfolio_config: {},
});

const DIFF: RunSourceDiff = {
  a: run("r5", 5),
  b: run("r8", 8, "generated"),
  added: 1,
  removed: 1,
  lines: [
    { op: "same", a: 1, b: 1, text: "Strategy: Momentum" },
    { op: "del", a: 2, text: "    EntrySetup: C > ma_30" },
    { op: "add", b: 2, text: "    EntrySetup: C > ma_50" },
    { op: "gap" },
    { op: "same", a: 9, b: 9, text: "    Quantity: 20%" },
  ],
  config_changes: [{ key: "strategies[Momentum].entry_setup", run_a: "C > ma_30", run_b: "C > ma_50" }],
};

beforeEach(() => {
  api.getRunSourceDiff.mockReset();
  api.restoreRunVersion.mockReset();
  useRunHistoryStore.setState({ diff: null, viewRequest: null });
});

describe("SourceDiffDialog", () => {
  it("is closed until a diff is requested", () => {
    render(<SourceDiffDialog />);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("shows the settings that differ and the script lines, with line numbers", async () => {
    api.getRunSourceDiff.mockResolvedValue(DIFF);
    render(<SourceDiffDialog />);
    useRunHistoryStore.getState().openDiff("r5", "r8");
    await screen.findByText("strategies[Momentum].entry_setup");
    expect(api.getRunSourceDiff).toHaveBeenCalledWith("r5", "r8");
    expect(screen.getByRole("heading", { level: 3 }).textContent).toContain("#5 ma 30");
    expect(screen.getByText("written from settings")).toBeTruthy(); // run #8's script is generated
    const deleted = document.querySelector('[data-op="del"]')!;
    expect(deleted.textContent).toContain("EntrySetup: C > ma_30");
    expect(deleted.textContent).toContain("2");
    expect(document.querySelector('[data-op="add"]')!.textContent).toContain("C > ma_50");
    expect(screen.getByText("⋯")).toBeTruthy();
  });

  it("restores the older run and closes", async () => {
    api.getRunSourceDiff.mockResolvedValue(DIFF);
    api.restoreRunVersion.mockResolvedValue({});
    const restored = vi.fn();
    window.addEventListener("photondesk:session-restored", restored);
    render(<SourceDiffDialog />);
    useRunHistoryStore.getState().openDiff("r5", "r8");
    fireEvent.click(await screen.findByRole("button", { name: "Restore #5 ma 30" }));
    await waitFor(() => expect(api.restoreRunVersion).toHaveBeenCalledWith("r5"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect((restored.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", runId: "r5" });
    window.removeEventListener("photondesk:session-restored", restored);
  });

  it("opens the older run's script in its portfolio's editor", async () => {
    api.getRunSourceDiff.mockResolvedValue(DIFF);
    render(<SourceDiffDialog />);
    useRunHistoryStore.getState().openDiff("r5", "r8");
    fireEvent.click(await screen.findByRole("button", { name: "Open #5 ma 30 in editor" }));
    expect(useRunHistoryStore.getState().viewRequest).toEqual({ sessionId: "s1", runId: "r5" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("closes on Escape and reports a failed load", async () => {
    api.getRunSourceDiff.mockRejectedValue(new Error("Run nope not found"));
    render(<SourceDiffDialog />);
    useRunHistoryStore.getState().openDiff("nope", "r8");
    expect(await screen.findByText("Run nope not found")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
