import { describe, expect, it } from "vitest";
import { EditorState } from "@codemirror/state";
import { ensureSyntaxTree } from "@codemirror/language";
import { headerOf, rtsLang, scriptNames, sectionAt, strategyCount } from "../rts-lang";

const SCRIPT = `// a comment
Settings:
    AccountSize: 100000
Data:
    Fast: MA(C, 20)   // fast average
    Slow: MA(C, 100)
Parameters:
    Len: 20
Strategy: Trend Long
    Side: Long
    EntrySetup: Cross(Fast, Slow) and #Rank ROC(C, 5) <= 3
StatsGroup: Both
    Using: TrendLong
`;

describe("rts-lang structure", () => {
  it("recognises section headers only for section keywords", () => {
    expect(headerOf("Settings:")).toBe("settings");
    expect(headerOf("Strategy: Trend")).toBe("strategy");
    expect(headerOf("    Side: Long")).toBeNull();
    expect(headerOf("AccountSize: 5")).toBeNull();
  });

  it("finds the section a line is in", () => {
    const lines = SCRIPT.split("\n");
    expect(sectionAt(lines, 3)).toBe("settings");
    expect(sectionAt(lines, 5)).toBe("data");
    expect(sectionAt(lines, 11)).toBe("strategy");
    expect(sectionAt(lines, 1)).toBeNull();
  });

  it("lists the script's own names with their formulas", () => {
    const names = scriptNames(SCRIPT);
    expect(names).toContainEqual({ name: "Fast", kind: "Data item", value: "MA(C, 20)" });
    expect(names).toContainEqual({ name: "Len", kind: "Parameter", value: "20" });
    // Spaces in a strategy name are removed, as RealTest does.
    expect(names).toContainEqual({ name: "TrendLong", kind: "Strategy" });
    expect(names).toContainEqual({ name: "Both", kind: "StatsGroup" });
    expect(names.find((n) => n.name === "Side")).toBeUndefined();
  });

  it("counts strategies", () => {
    expect(strategyCount(SCRIPT)).toBe(1);
  });

  it("highlights headers, keys, functions and comments", () => {
    const state = EditorState.create({ doc: SCRIPT, extensions: [rtsLang()] });
    const tree = ensureSyntaxTree(state, state.doc.length, 5000);
    expect(tree).not.toBeNull();
    const kinds = new Map<string, string>();
    tree!.iterate({
      enter(node) {
        const text = state.doc.sliceString(node.from, node.to);
        if (text && node.type.name !== "Document") kinds.set(text, node.type.name);
      },
    });
    expect(kinds.get("Settings")).toBe("keyword");
    expect(kinds.get("AccountSize")).toBe("propertyName");
    expect(kinds.get("// a comment")).toBe("lineComment");
    expect(kinds.get("#Rank")).toBe("keyword");
    expect(kinds.get("and")).toBe("operatorKeyword");
  });
});
