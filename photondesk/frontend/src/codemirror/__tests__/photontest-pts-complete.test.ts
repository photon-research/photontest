import { describe, it, expect } from "vitest";
import { EditorState } from "@codemirror/state";
import { CompletionContext } from "@codemirror/autocomplete";
import {
  ptsCompletionSource,
  currentPtsSection,
  PTS_SECTIONS,
  PTS_FIELDS_BY_SECTION,
  PTS_EXPRESSION_FIELDS,
} from "../photontest-pts-complete";

/** Build a CompletionContext at the end of `doc` (cursor at `pos`, default end). */
function ctx(doc: string, pos?: number, explicit = true) {
  const state = EditorState.create({ doc });
  return new CompletionContext(state, pos ?? doc.length, explicit);
}

async function complete(doc: string, pos?: number) {
  const result = await ptsCompletionSource(ctx(doc, pos));
  return result;
}

describe("currentPtsSection", () => {
  it("returns null before any section header", () => {
    expect(currentPtsSection("# a comment\n", 11)).toBeNull();
  });

  it("tracks the nearest preceding section header", () => {
    const doc = "Portfolio: Demo\n    Capital: 100000\nStrategy: S\n    En";
    expect(currentPtsSection(doc, doc.length)).toBe("strategy");
  });

  it("treats the portfolio header line itself as portfolio", () => {
    const doc = "Portfolio: Demo\n    ";
    expect(currentPtsSection(doc, doc.length)).toBe("portfolio");
  });
});

describe("ptsCompletionSource — section headers", () => {
  it("filters section keywords by the typed prefix", async () => {
    const result = await complete("Por");
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels).toContain("Portfolio:");
    expect(labels).not.toContain("Strategy:");
  });

  it("offers all section keywords on an empty start-of-line", async () => {
    const result = await complete("");
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels).toContain("Portfolio:");
    expect(labels).toContain("Strategy:");
  });

  it("exposes the full section list", () => {
    expect(PTS_SECTIONS).toContain("Portfolio");
    expect(PTS_SECTIONS).toContain("Strategy");
    expect(PTS_SECTIONS).toContain("Settings");
    expect(PTS_SECTIONS).toContain("Data");
  });
});

describe("ptsCompletionSource — field keys", () => {
  it("suggests strategy fields when typing an indented key inside a Strategy section", async () => {
    const doc = "Strategy: S\n    Ent";
    const result = await complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels.some((l) => l.startsWith("EntrySetup"))).toBe(true);
  });

  it("suggests portfolio fields inside a Portfolio section", async () => {
    const doc = "Portfolio: Demo\n    Cap";
    const result = await complete(doc);
    const labels = result!.options.map((o) => o.label);
    expect(labels.some((l) => l.startsWith("Capital"))).toBe(true);
  });

  it("does not offer strategy fields inside a Portfolio section", async () => {
    const doc = "Portfolio: Demo\n    Ent";
    const result = await complete(doc);
    const labels = result?.options.map((o) => o.label) ?? [];
    expect(labels.some((l) => l.startsWith("EntrySetup"))).toBe(false);
  });

  it("exposes per-section field maps and the expression-field set", () => {
    expect(PTS_FIELDS_BY_SECTION.strategy.map((f) => f.name)).toContain("EntrySetup");
    expect(PTS_FIELDS_BY_SECTION.portfolio.map((f) => f.name)).toContain("Capital");
    expect(PTS_EXPRESSION_FIELDS).toContain("entrysetup");
    expect(PTS_EXPRESSION_FIELDS).toContain("exitrule");
  });
});

describe("ptsCompletionSource — expression completions after expr-valued fields", () => {
  it("offers expression completions after `EntrySetup:`", async () => {
    const doc = "Strategy: S\n    EntrySetup: RS";
    const result = await complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels).toContain("RSI");
  });

  it("offers price/var completions after `ExitRule:`", async () => {
    const doc = "Strategy: S\n    ExitRule: ";
    const result = await complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels).toContain("C");
  });

  it("does NOT offer expression completions after a non-expression field like Capital", async () => {
    const doc = "Portfolio: Demo\n    Capital: 10";
    const result = await complete(doc);
    // A number value — no expression identifier completions (RSI etc.)
    const labels = result?.options.map((o) => o.label) ?? [];
    expect(labels).not.toContain("RSI");
  });
});

describe("ptsCompletionSource — metadata directives", () => {
  it("suggests aggregate directives on a continuation line starting with #", async () => {
    const doc = "Strategy: S\n    SetupScore: rsi_14\n        #ra";
    const result = await complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels).toContain("#rank");
  });
});
