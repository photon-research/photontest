import { describe, it, expect } from "vitest";
import {
  DATA_PRESETS,
  KNOWN_FLEXDATA_UNIVERSES,
  resolvePreset,
  applyPresetEngineOptions,
} from "../dataPresets";

describe("dataPresets — preset validation & engine mapping", () => {
  it("maps a known universe preset to data_source='flexdata' + flexdata_universe", () => {
    const resolved = resolvePreset("flexdata:sp500");
    expect(resolved).not.toBeNull();
    expect(resolved!.dataSource).toBe("flexdata");
    expect(resolved!.engineOptions.flexdata_universe).toBe("sp500");
    // Reproducible-research defaults are carried.
    expect(resolved!.engineOptions.flexdata_kwargs).toMatchObject({ sync: false, membership: "column" });
  });

  it("does NOT encode a universe as a bare 'flexdata:<name>' data_source", () => {
    // Guard against the original bug: universe via data_source prefix is wrong
    // (engine parses it as the single symbol "sp500").
    const resolved = resolvePreset("flexdata:sp500");
    expect(resolved!.dataSource).not.toBe("flexdata:sp500");
  });

  it("maps the builtin demo preset to a bare data_source with no universe opts", () => {
    const resolved = resolvePreset("demo_etf");
    expect(resolved).not.toBeNull();
    expect(resolved!.dataSource).toBe("demo_etf");
    expect(resolved!.engineOptions).toEqual({});
  });

  it("rejects a bogus / misspelled preset id", () => {
    expect(resolvePreset("flexdata:sp5000")).toBeNull();
    expect(resolvePreset("not-a-preset")).toBeNull();
    expect(resolvePreset("")).toBeNull();
  });

  it("every preset id is unique and resolvable", () => {
    const ids = DATA_PRESETS.map((p) => p.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) {
      expect(resolvePreset(id)).not.toBeNull();
    }
  });

  it("every flexdata_universe preset uses a known universe identifier", () => {
    for (const p of DATA_PRESETS) {
      if (p.kind === "flexdata_universe") {
        expect(KNOWN_FLEXDATA_UNIVERSES).toContain(p.engineOptions.flexdata_universe);
      }
    }
  });
});

describe("applyPresetEngineOptions", () => {
  it("sets universe keys when applying a universe preset", () => {
    const next = applyPresetEngineOptions(
      { engine: "photon" },
      resolvePreset("flexdata:nasdaq100")!,
    );
    expect(next.engine).toBe("photon"); // unrelated keys preserved
    expect(next.flexdata_universe).toBe("nasdaq100");
  });

  it("clears stale universe keys when switching to a plain file/builtin", () => {
    const existing = {
      engine: "photon",
      flexdata_universe: "sp500",
      flexdata_kwargs: { sync: false },
    };
    const next = applyPresetEngineOptions(existing, { dataSource: "demo_etf", engineOptions: {} });
    expect(next.engine).toBe("photon");
    expect(next.flexdata_universe).toBeUndefined();
    expect(next.flexdata_kwargs).toBeUndefined();
  });

  it("does not mutate the input object", () => {
    const existing = { flexdata_universe: "sp500" };
    applyPresetEngineOptions(existing, { dataSource: "demo_etf", engineOptions: {} });
    expect(existing.flexdata_universe).toBe("sp500");
  });
});
