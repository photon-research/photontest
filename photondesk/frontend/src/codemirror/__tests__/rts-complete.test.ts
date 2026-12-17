import { describe, expect, it } from "vitest";
import { EditorState } from "@codemirror/state";
import { CompletionContext, type CompletionResult } from "@codemirror/autocomplete";
import { hoverDocAt, itemsFor, placeAt, rtsCompletionSource } from "../rts-complete";
import type { RtsReference } from "@/types/rts";

const REF: RtsReference = {
  sections: [
    { name: "Settings", doc: "Account size, test dates." },
    { name: "Strategy", doc: "One trading strategy." },
    { name: "Data", doc: "Named formulas." },
  ],
  items: {
    settings: [{ name: "AccountSize", doc: "Applied." }],
    import: [{ name: "CSVFile", doc: "One file." }],
    strategy: [{ name: "EntrySetup", doc: "Entry signal." }, { name: "ExitRule", doc: "Exits." }],
    group: [{ name: "Using", doc: "The strategies." }],
  },
  functions: [
    { name: "MA", doc: "Simple Moving Average", signature: "MA(series, period)" },
    { name: "#Rank", doc: "Rank across symbols", signature: "#Rank x" },
  ],
  fields: [{ name: "BarsHeld", doc: "Bars since entry." }],
};

const SCRIPT = `Settings:
    AccountSize: 100000
Data:
    Fast: MA(C, 20)
Strategy: Trend
    Side: Long
    EntrySetup: Fast > MA(C, 50)
`;

function complete(doc: string, pos: number, explicit = true): CompletionResult | null {
  const state = EditorState.create({ doc });
  const source = rtsCompletionSource(() => REF);
  return source(new CompletionContext(state, pos, explicit)) as CompletionResult | null;
}

const labels = (r: CompletionResult | null) => (r?.options ?? []).map((o) => o.label);

describe("rts completion", () => {
  it("knows where the cursor is on a line", () => {
    expect(placeAt("Str", 3)).toBe("header");
    expect(placeAt("    Ent", 7)).toBe("key");
    expect(placeAt("    EntrySetup: C > M", 21)).toBe("value");
  });

  it("offers section names at the start of a line", () => {
    const doc = `${SCRIPT}Sett`;
    const result = complete(doc, doc.length);
    expect(labels(result)).toContain("Settings:");
    expect(result!.from).toBe(doc.length - 4);
  });

  it("offers the section's item keys when indented", () => {
    const doc = `${SCRIPT}    Ex`;
    expect(labels(complete(doc, doc.length))).toEqual(["EntrySetup", "ExitRule"]);
    const settings = "Settings:\n    Acc";
    expect(labels(complete(settings, settings.length))).toEqual(["AccountSize"]);
  });

  it("offers functions with signatures, fields and the script's own names in a formula", () => {
    const doc = `${SCRIPT}    ExitRule: F`;
    const result = complete(doc, doc.length);
    const names = labels(result);
    expect(names).toEqual(expect.arrayContaining(["MA", "#Rank", "BarsHeld", "Fast", "Trend", "and"]));
    const ma = result!.options.find((o) => o.label === "MA")!;
    expect(ma.detail).toBe("MA(series, period)");
    expect(ma.apply).toBe("MA(");
    const own = result!.options.find((o) => o.label === "Fast")!;
    expect(own.detail).toBe("Data item");
  });

  it("maps sections to their item lists", () => {
    expect(itemsFor(REF, "testsettings")).toBe(REF.items.settings);
    expect(itemsFor(REF, "template")).toBe(REF.items.strategy);
    expect(itemsFor(REF, "combined")).toBe(REF.items.group);
    expect(itemsFor(REF, "data")).toEqual([]);
  });
});

describe("rts hover", () => {
  const state = EditorState.create({ doc: SCRIPT });
  const at = (text: string, offset = 1) => SCRIPT.indexOf(text) + offset;

  it("explains sections, items, functions and the script's own names", () => {
    expect(hoverDocAt(state, at("Settings"), REF)?.doc.doc).toBe("Account size, test dates.");
    expect(hoverDocAt(state, at("EntrySetup"), REF)?.doc.doc).toBe("Entry signal.");
    const ma = hoverDocAt(state, at("MA(C, 50)"), REF)!;
    expect(ma.doc.signature).toBe("MA(series, period)");
    expect(hoverDocAt(state, at("Fast >"), REF)?.doc.doc).toBe("Data item: MA(C, 20)");
  });

  it("says nothing over plain values", () => {
    expect(hoverDocAt(state, at("100000"), REF)).toBeNull();
  });
});
