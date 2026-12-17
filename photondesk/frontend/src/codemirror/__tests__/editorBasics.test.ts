import { EditorState } from "@codemirror/state";
import { undo } from "@codemirror/commands";
import { searchKeymap } from "@codemirror/search";
import { EditorView } from "@codemirror/view";
import { describe, expect, it } from "vitest";
import { editorBasics } from "../editorBasics";

describe("editorBasics", () => {
  it("undoes a programmatic edit", () => {
    const parent = document.createElement("div");
    document.body.appendChild(parent);
    const view = new EditorView({
      parent,
      state: EditorState.create({ doc: "before", extensions: editorBasics() }),
    });
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: "after" } });

    const undone = undo(view);

    expect(undone).toBe(true);
    expect(view.state.doc.toString()).toBe("before");
    view.destroy();
    parent.remove();
  });

  it("registers the search keymap for multi-line editors", () => {
    const bindings = collectKeyBindings(editorBasics());

    for (const searchBinding of searchKeymap) {
      expect(bindings).toContain(searchBinding);
    }
  });
});

function collectKeyBindings(extension: unknown): unknown[] {
  const bindings: unknown[] = [];
  const seen = new Set<unknown>();
  const visit = (node: unknown) => {
    if (node == null || typeof node !== "object" || seen.has(node)) return;
    seen.add(node);
    if (Array.isArray(node)) {
      node.forEach(visit);
      return;
    }
    const object = node as Record<string, unknown>;
    if (typeof object.key === "string" && typeof object.run === "function") {
      bindings.push(node);
    }
    Object.values(object).forEach(visit);
  };
  visit(extension);
  return bindings;
}
