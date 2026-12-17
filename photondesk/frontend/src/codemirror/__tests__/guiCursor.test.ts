import { describe, it, expect } from "vitest";
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import { clipUtf8, cursorOf, getScriptCursor, guiCursorTracker, requestScriptLine, SELECTION_MAX_BYTES } from "../guiCursor";
import { rtsFlash } from "../rts-lint";

const mount = (sessionId: string, doc: string) =>
  new EditorView({
    state: EditorState.create({ doc, extensions: [rtsFlash, guiCursorTracker(sessionId)] }),
    parent: document.body,
  });

describe("guiCursor", () => {
  it("clips a selection to 2 KB of UTF-8 without splitting a character", () => {
    expect(clipUtf8("abc")).toBe("abc");
    const clipped = clipUtf8("é".repeat(2000));
    expect(new TextEncoder().encode(clipped).length).toBe(SELECTION_MAX_BYTES);
    expect(clipUtf8("aé", 2)).toBe("a");
  });

  it("reports line, column and the selected text", () => {
    const doc = EditorState.create({ doc: "Strategy: A\n    Side: Long\n" }).doc;
    expect(cursorOf(doc, 16, 16, 16)).toEqual({ line: 2, col: 5, selection: null });
    expect(cursorOf(doc, 22, 26, 26)).toEqual({ line: 2, col: 15, selection: "Long" });
    const big = EditorState.create({ doc: "x".repeat(10_000) }).doc;
    expect(cursorOf(big, 0, 10_000, 10_000).selection).toHaveLength(SELECTION_MAX_BYTES);
  });

  it("tracks the script's cursor and shows a requested line, also before the editor mounts", async () => {
    requestScriptLine("s-late", 2);
    const view = mount("s-late", "one\ntwo two\nthree");
    await Promise.resolve();
    expect(view.state.selection.main.from).toBe(4);
    expect(view.state.selection.main.to).toBe(11); // the whole line
    expect(getScriptCursor("s-late")).toEqual({ line: 2, col: 8, selection: "two two" });
    view.destroy();
  });

  it("shows a line in a script already on screen, at the asked column", () => {
    const view = mount("s-open", "one\ntwo\nthree");
    requestScriptLine("s-open", 3, 2);
    // The asked character is selected, so the cursor (selection head) is just after it.
    expect(getScriptCursor("s-open")).toEqual({ line: 3, col: 3, selection: "h" });
    view.destroy();
  });
});
