import { describe, it, expect, beforeEach } from "vitest";
import { EditorState } from "@codemirror/state";
import { EditorView } from "@codemirror/view";
import {
  registerFocusedEditor,
  clearFocusedEditor,
  getFocusedEditor,
  insertIntoFocusedEditor,
  focusTracker,
} from "../focusedEditor";

function makeView(doc = ""): EditorView {
  const state = EditorState.create({ doc });
  return new EditorView({ state });
}

describe("focusedEditor registry", () => {
  beforeEach(() => {
    clearFocusedEditor();
  });

  it("has no focused editor by default", () => {
    expect(getFocusedEditor()).toBeNull();
  });

  it("tracks the most-recently registered view", () => {
    const a = makeView();
    const b = makeView();
    registerFocusedEditor(a);
    expect(getFocusedEditor()).toBe(a);
    registerFocusedEditor(b);
    expect(getFocusedEditor()).toBe(b);
    a.destroy();
    b.destroy();
  });

  it("clearFocusedEditor(view) only clears when it matches the current view", () => {
    const a = makeView();
    const b = makeView();
    registerFocusedEditor(a);
    clearFocusedEditor(b); // not the current one
    expect(getFocusedEditor()).toBe(a);
    clearFocusedEditor(a);
    expect(getFocusedEditor()).toBeNull();
    a.destroy();
    b.destroy();
  });
});

describe("insertIntoFocusedEditor", () => {
  beforeEach(() => {
    clearFocusedEditor();
  });

  it("returns false when no editor is focused", () => {
    expect(insertIntoFocusedEditor("C")).toBe(false);
  });

  it("inserts text at the cursor of the focused editor", () => {
    const view = makeView("ab");
    view.dispatch({ selection: { anchor: 1 } });
    registerFocusedEditor(view);
    const ok = insertIntoFocusedEditor("X");
    expect(ok).toBe(true);
    expect(view.state.doc.toString()).toBe("aXb");
    // cursor advances past the inserted text
    expect(view.state.selection.main.head).toBe(2);
    view.destroy();
  });

  it("replaces the active selection", () => {
    const view = makeView("abcd");
    view.dispatch({ selection: { anchor: 1, head: 3 } });
    registerFocusedEditor(view);
    insertIntoFocusedEditor("X");
    expect(view.state.doc.toString()).toBe("aXd");
    view.destroy();
  });
});

describe("focusTracker extension", () => {
  beforeEach(() => {
    clearFocusedEditor();
  });

  it("clears the registry when the tracked view is destroyed", () => {
    const state = EditorState.create({ doc: "x", extensions: [focusTracker()] });
    const view = new EditorView({ state });
    registerFocusedEditor(view);
    expect(getFocusedEditor()).toBe(view);
    view.destroy();
    expect(getFocusedEditor()).toBeNull();
  });

  it("destroy does not clear a sibling that became focused later", () => {
    const a = new EditorView({ state: EditorState.create({ extensions: [focusTracker()] }) });
    const b = makeView();
    registerFocusedEditor(a);
    registerFocusedEditor(b);
    a.destroy();
    expect(getFocusedEditor()).toBe(b);
    b.destroy();
  });
});
