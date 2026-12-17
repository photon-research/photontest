import { afterEach, describe, expect, it, vi } from "vitest";
import { EditorState, Text } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { diagnosticCount, forEachDiagnostic } from "@codemirror/lint";
import { diagnosticRange, jumpTo, rtsFlash, rtsLiveCheck, toCmDiagnostics } from "../rts-lint";
import type { RtsCheckResult, RtsDiagnostic } from "@/types/rts";

const doc = Text.of(["Settings:", "    AccountSize: 100000", "Strategy: X"]);

function diag(line: number, col: number, endCol: number, extra: Partial<RtsDiagnostic> = {}): RtsDiagnostic {
  return { file: "/s.rts", line, col, end_line: line, end_col: endCol, severity: "error", code: "script.error", message: "bad", in_script: true, ...extra };
}

describe("rts diagnostics", () => {
  it("maps 1-based line/col spans to editor offsets", () => {
    const line2 = doc.line(2);
    expect(diagnosticRange(doc, diag(2, 5, 24))).toEqual({ from: line2.from + 4, to: line2.to });
  });

  it("clamps spans past the text and gives empty spans one character", () => {
    expect(diagnosticRange(doc, diag(9, 1, 1))).toEqual({ from: doc.line(3).from, to: doc.line(3).from + 1 });
    const end = doc.line(1).to;
    expect(diagnosticRange(doc, diag(1, 50, 50))).toEqual({ from: end, to: end });
  });

  it("leaves Include'd files out of the inline marks", () => {
    const marks = toCmDiagnostics(doc, [diag(1, 1, 5), diag(2, 1, 2, { in_script: false, severity: "warning" })]);
    expect(marks).toHaveLength(1);
    expect(marks[0]).toMatchObject({ severity: "error", message: "bad", source: "script.error" });
  });
});

describe("rts live check", () => {
  afterEach(() => { vi.useRealTimers(); });

  it("checks 250 ms after an edit and drops the answer for an older text", async () => {
    vi.useFakeTimers();
    const calls: { text: string; resolve: (r: RtsCheckResult) => void; signal: AbortSignal }[] = [];
    const run = (text: string, signal: AbortSignal) =>
      new Promise<RtsCheckResult>((resolve) => { calls.push({ text, resolve, signal }); });
    const results: RtsCheckResult[] = [];
    const view = new EditorView({
      state: EditorState.create({
        doc: "Settings:",
        extensions: [rtsLiveCheck(run, { onChecking: () => {}, onResult: (r) => results.push(r), onError: () => {} })],
      }),
      parent: document.body,
    });
    await vi.advanceTimersByTimeAsync(0);
    expect(calls.map((c) => c.text)).toEqual(["Settings:"]);

    view.dispatch({ changes: { from: 9, insert: "\n" } });
    await vi.advanceTimersByTimeAsync(200);
    expect(calls).toHaveLength(1);
    await vi.advanceTimersByTimeAsync(60);
    expect(calls).toHaveLength(2);
    expect(calls[0].signal.aborted).toBe(true); // the stale request is cancelled

    const answer = { diagnostics: [diag(1, 1, 9)], errors: 1, warnings: 0 };
    calls[0].resolve(answer); // late answer for the old text
    await vi.advanceTimersByTimeAsync(0);
    expect(results).toHaveLength(0);
    calls[1].resolve(answer);
    await vi.advanceTimersByTimeAsync(0);
    expect(results).toEqual([answer]);
    expect(diagnosticCount(view.state)).toBe(1);
    let message = "";
    forEachDiagnostic(view.state, (d) => { message = d.message; });
    expect(message).toBe("bad");
    view.destroy();
  });

  it("jumps to a problem and flashes its line", () => {
    const view = new EditorView({
      state: EditorState.create({ doc: doc.toString(), extensions: [rtsFlash] }),
      parent: document.body,
    });
    jumpTo(view, diag(2, 5, 16));
    const line2 = view.state.doc.line(2);
    expect(view.state.selection.main.from).toBe(line2.from + 4);
    expect(view.state.selection.main.to).toBe(line2.from + 15);
    expect(view.dom.querySelector(".cm-rts-flash")?.textContent).toContain("AccountSize");
    view.destroy();
  });
});
