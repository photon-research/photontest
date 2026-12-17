import { describe, it, expect, vi } from "vitest";
import { toCmKey, editorActionsKeymap } from "../runKeymap";

describe("toCmKey", () => {
  it("maps ctrl+shift+enter to Mod-Shift-Enter", () => {
    expect(toCmKey("ctrl+shift+enter")).toBe("Mod-Shift-Enter");
  });

  it("maps ctrl+k to Mod-k", () => {
    expect(toCmKey("ctrl+k")).toBe("Mod-k");
  });

  it("maps alt+r to Alt-r", () => {
    expect(toCmKey("alt+r")).toBe("Alt-r");
  });

  it("maps meta to Mod", () => {
    expect(toCmKey("meta+k")).toBe("Mod-k");
  });

  it("title-cases multi-char non-modifier keys", () => {
    expect(toCmKey("ctrl+tab")).toBe("Mod-Tab");
  });
});

describe("editorActionsKeymap", () => {
  it("produces a binding whose run() invokes the action and returns true", () => {
    const spy = vi.fn();
    const ext = editorActionsKeymap([{ combo: "ctrl+shift+enter", run: spy }]);
    const binding = findBinding(ext, "Mod-Shift-Enter");
    expect(binding).toBeDefined();
    const handled = binding!.run!();
    expect(spy).toHaveBeenCalledTimes(1);
    expect(handled).toBe(true);
  });

  it("filters out actions with an empty combo", () => {
    const spy = vi.fn();
    const ext = editorActionsKeymap([
      { combo: "", run: spy },
      { combo: "ctrl+k", run: spy },
    ]);
    expect(findBinding(ext, "Mod-k")).toBeDefined();
    // only one binding registered (the empty combo was dropped)
    expect(collectBindings(ext).length).toBe(1);
  });
});

// --- helpers ---------------------------------------------------------------
// editorActionsKeymap returns Prec.highest(keymap.of([...])). We dig the raw
// binding objects out of the extension tree so the test can invoke run()
// directly (the deterministic wiring assertion the spec calls for).

interface CmBinding {
  key?: string;
  run?: () => boolean;
  preventDefault?: boolean;
}

function collectBindings(ext: unknown): CmBinding[] {
  const found: CmBinding[] = [];
  const seen = new Set<unknown>();
  const visit = (node: unknown) => {
    if (node == null || typeof node !== "object" || seen.has(node)) return;
    seen.add(node);
    if (Array.isArray(node)) {
      node.forEach(visit);
      return;
    }
    const obj = node as Record<string, unknown>;
    if (typeof obj.key === "string" && typeof obj.run === "function") {
      found.push(obj as CmBinding);
    }
    for (const v of Object.values(obj)) visit(v);
  };
  visit(ext);
  return found;
}

function findBinding(ext: unknown, key: string): CmBinding | undefined {
  return collectBindings(ext).find((b) => b.key === key);
}
