import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import RtsSourceEditor from "../RtsSourceEditor";
import { resetRtsReferenceForTests, useRtsScriptStore } from "@/stores/rtsScriptStore";
import type { RtsCheckResult } from "@/types/rts";

const SCRIPT = "Settings:\n    AccountSize: 100000\nStrategy: A\n    Side: Long\nStrategy: B\n    Side: Long\n";

const RESULT: RtsCheckResult = {
  errors: 1,
  warnings: 1,
  diagnostics: [
    { file: "/s.rts", line: 3, col: 1, end_line: 3, end_col: 12, severity: "error", code: "script.error", message: "Strategy 'A' has no EntrySetup", in_script: true },
    { file: "/inc.rts", line: 2, col: 1, end_line: 2, end_col: 3, severity: "warning", code: "script.warning", message: "ignored", in_script: false },
  ],
};

describe("RtsSourceEditor", () => {
  let check: ReturnType<typeof vi.fn>;
  beforeEach(() => {
    resetRtsReferenceForTests();
    check = vi.fn().mockResolvedValue(RESULT);
    useRtsScriptStore.setState({ check: check as never, loadReference: vi.fn().mockResolvedValue(undefined) });
  });
  afterEach(() => { vi.restoreAllMocks(); });

  it("checks the script and lists its problems with counts", async () => {
    render(<RtsSourceEditor value={SCRIPT} onChange={vi.fn()} originPath="/s.rts" />);
    await waitFor(() => expect(screen.getByTestId("rts-problems-header").textContent).toContain("1 error"));
    const header = screen.getByTestId("rts-problems-header").textContent!;
    expect(header).toContain("1 warning");
    expect(header).toContain("2 strategies");
    expect(header).not.toContain("ok");
    expect(check).toHaveBeenCalledWith(SCRIPT, "/s.rts", expect.any(AbortSignal));
    const rows = screen.getAllByTestId("rts-problem");
    expect(rows[0].textContent).toContain("3:1");
    expect(rows[0].textContent).toContain("no EntrySetup");
    // A problem in an Include'd file names the file and cannot be jumped to.
    expect(rows[1].textContent).toContain("inc.rts 2:1");
    expect((rows[1] as HTMLButtonElement).disabled).toBe(true);
  });

  it("says ok when there are no errors", async () => {
    check.mockResolvedValue({ errors: 0, warnings: 0, diagnostics: [] });
    render(<RtsSourceEditor value={SCRIPT} onChange={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId("rts-problems-header").textContent).toContain("ok"));
    expect(check).toHaveBeenCalledWith(SCRIPT, null, expect.any(AbortSignal));
  });

  it("jumps to the line of a problem", async () => {
    render(<RtsSourceEditor value={SCRIPT} onChange={vi.fn()} />);
    const row = await screen.findAllByTestId("rts-problem");
    await act(async () => { fireEvent.click(row[0]); });
    await waitFor(() => expect(document.querySelector(".cm-rts-flash")?.textContent).toBe("Strategy: A"));
  });

  it("shows when the check cannot run", async () => {
    check.mockRejectedValue(new Error("500: boom"));
    render(<RtsSourceEditor value={SCRIPT} onChange={vi.fn()} />);
    await waitFor(() => expect(screen.getByTestId("rts-problems-header").textContent).toContain("Check unavailable: 500: boom"));
  });

  it("a past version is read-only and not checked", async () => {
    render(<RtsSourceEditor value={SCRIPT} onChange={vi.fn()} readOnly />);
    expect(screen.queryByTestId("rts-problems")).toBeNull();
    await new Promise((r) => setTimeout(r, 20));
    expect(check).not.toHaveBeenCalled();
  });
});

describe("RtsSourceEditor undo history", () => {
  it("keeps a script's undo history when its tab is hidden and shown again", async () => {
    resetRtsReferenceForTests();
    useRtsScriptStore.setState({
      check: vi.fn().mockResolvedValue({ errors: 0, warnings: 0, diagnostics: [] }),
      loadReference: vi.fn().mockResolvedValue(undefined),
    });
    const { EditorView } = await import("@codemirror/view");
    const { undo } = await import("@codemirror/commands");
    let text = "Settings:\n";
    const first = render(<RtsSourceEditor sessionId="keep-1" value={text} onChange={(t) => { text = t; }} />);
    const view = EditorView.findFromDOM(first.container.querySelector(".cm-editor") as HTMLElement)!;
    act(() => { view.dispatch({ changes: { from: view.state.doc.length, insert: "    AccountSize: 5\n" } }); });
    first.unmount();

    const second = render(<RtsSourceEditor sessionId="keep-1" value={text} onChange={(t) => { text = t; }} />);
    const again = EditorView.findFromDOM(second.container.querySelector(".cm-editor") as HTMLElement)!;
    expect(again.state.doc.toString()).toBe("Settings:\n    AccountSize: 5\n");
    act(() => { undo(again); });
    expect(again.state.doc.toString()).toBe("Settings:\n");
  });
});
