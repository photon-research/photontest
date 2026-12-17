import { describe, it, expect, vi } from "vitest";
import { EditorState } from "@codemirror/state";
import { CompletionContext, type CompletionResult } from "@codemirror/autocomplete";
import {
  portfolioJsonCompletionSource,
  PORTFOLIO_SCHEMA_KEYS,
  STRATEGY_SCHEMA_KEYS,
} from "../json-schema-complete";

vi.mock("@/api/engineOptions", () => ({
  loadEngineOptionsSchema: () =>
    Promise.resolve([
      { key: "tf_data", control: "json", default: null, options: null, description: "", section: "advanced" },
      { key: "engine", control: "select", default: "photon", options: ["photon", "advanced_fast"], description: "", section: "common" },
    ]),
}));

function complete(doc: string, pos?: number, explicit = true) {
  const state = EditorState.create({ doc });
  const ctx = new CompletionContext(state, pos ?? doc.length, explicit);
  return portfolioJsonCompletionSource(ctx) as CompletionResult | null;
}

describe("portfolioJsonCompletionSource", () => {
  it("exposes the schema key sets", () => {
    expect(PORTFOLIO_SCHEMA_KEYS).toContain("initial_capital");
    expect(PORTFOLIO_SCHEMA_KEYS).toContain("strategies");
    expect(STRATEGY_SCHEMA_KEYS).toContain("entry_setup");
    expect(STRATEGY_SCHEMA_KEYS).toContain("exit_rule");
  });

  it("suggests portfolio keys at the top level when typing a key", () => {
    const doc = `{\n  "ini`;
    const result = complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels.some((l) => l.includes("initial_capital"))).toBe(true);
  });

  it("suggests strategy keys inside a strategies array object", () => {
    const doc = `{\n  "strategies": [\n    {\n      "entr`;
    const result = complete(doc);
    expect(result).not.toBeNull();
    const labels = result!.options.map((o) => o.label);
    expect(labels.some((l) => l.includes("entry_setup"))).toBe(true);
  });

  it("does not offer strategy-only keys at the top level", () => {
    const doc = `{\n  "ent`;
    const result = complete(doc);
    const labels = result?.options.map((o) => o.label) ?? [];
    // entry_setup is strategy-only; should not appear at portfolio root
    expect(labels.some((l) => l.includes("entry_setup"))).toBe(false);
  });

  it("returns null when the cursor is inside a string value (not a key)", () => {
    // After a colon, inside a value position — schema key completion should not fire.
    const doc = `{\n  "name": "my po`;
    const result = complete(doc);
    expect(result).toBeNull();
  });

  it("offers position_mode on a strategy, not at the portfolio root", async () => {
    const root = await complete(`{\n  "position`);
    expect(root).toBeNull();
    const strategy = await complete(`{\n  "strategies": [\n    {\n      "position`);
    expect(strategy!.options.map((o) => o.label)).toContain("position_mode");
  });

  it("suggests engine options from the served schema", async () => {
    const tf = await complete(`{"engine_options": {"tf_`);
    expect(tf!.options.map((o) => o.label)).toContain("tf_data");
    const engine = await complete(`{"engine_options": {"eng`);
    expect(engine!.options[0].detail).toBe('"photon" | "advanced_fast"');
  });
});
