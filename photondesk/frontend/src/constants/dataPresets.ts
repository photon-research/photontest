/**
 * Vetted data-source presets that map to the engine's *actual* accepted shapes.
 *
 * Background (see ../../../docs/data/DATA_SOURCES.md and
 * photontest_gui/adapters/photontest_adapter.py):
 *
 *   - A flexdata *universe* (S&P 500, Nasdaq 100, ...) is NOT selected by an
 *     arbitrary `data_source` prefix string. `data_source="flexdata:sp500"` is
 *     parsed by the engine as the inline *symbol* "sp500" (a single ticker),
 *     which silently mismatches what the user intended.
 *   - The correct form is `data_source="flexdata"` PLUS
 *     `engine_options.flexdata_universe="sp500"`.
 *   - Inline-symbol providers (yfinance / binancevision / flexdata:AAA,BBB) use a
 *     prefixed `data_source` and no extra engine_options.
 *   - `demo_etf` is the built-in no-network smoke dataset.
 *
 * Each preset therefore resolves to a concrete `{ dataSource, engineOptions }`
 * pair that the engine accepts. The list is a vetted constant; unknown / bogus
 * preset ids are rejected by `resolvePreset`.
 */

export type PresetKind = "builtin" | "flexdata_universe" | "inline";

export interface DataPreset {
  /** Stable id used as the preset key (and persisted on the chip). */
  id: string;
  /** Human label for the chip. */
  label: string;
  /** Provider/kind grouping. */
  kind: PresetKind;
  /** The `data_source` string the engine receives. */
  dataSource: string;
  /**
   * Engine options that MUST accompany this data source for it to resolve
   * correctly (e.g. `flexdata_universe`). Empty for inline/builtin presets.
   */
  engineOptions: Record<string, unknown>;
}

/**
 * Engine-accepted flexdata universe identifiers passed through to
 * `fd.get(universe=...)`. These are the names documented in DATA_SOURCES.md /
 * FLEXDATA_PLAYBOOK.md. flexdata accepts the string verbatim, so this list is
 * the vetted allow-list the GUI offers (rather than free-form prefixes).
 */
export const KNOWN_FLEXDATA_UNIVERSES = [
  "sp500",
  "nasdaq100",
  "russell2000",
  "etf_universe",
  "crypto_top50",
] as const;

/** Reproducible-research default kwargs for universe reads (offline, PIT membership). */
const DEFAULT_UNIVERSE_KWARGS = { sync: false, membership: "column" } as const;

function universePreset(id: string, label: string, universe: string): DataPreset {
  return {
    id,
    label,
    kind: "flexdata_universe",
    dataSource: "flexdata",
    engineOptions: {
      flexdata_universe: universe,
      flexdata_kwargs: { ...DEFAULT_UNIVERSE_KWARGS },
    },
  };
}

export const DATA_PRESETS: DataPreset[] = [
  { id: "demo_etf", label: "Demo ETF", kind: "builtin", dataSource: "demo_etf", engineOptions: {} },
  universePreset("flexdata:sp500", "S&P 500", "sp500"),
  universePreset("flexdata:nasdaq100", "Nasdaq 100", "nasdaq100"),
  universePreset("flexdata:russell2000", "Russell 2000", "russell2000"),
  universePreset("flexdata:etf_universe", "ETF Universe", "etf_universe"),
  universePreset("flexdata:crypto_top50", "Crypto Top 50", "crypto_top50"),
];

/** Keys this module owns and may clear when switching presets. */
const PRESET_OWNED_ENGINE_KEYS = ["flexdata_universe", "flexdata_universe_kwargs", "flexdata_kwargs"] as const;

export interface ResolvedPreset {
  dataSource: string;
  /**
   * The full set of preset-owned engine_options to apply. Keys absent here that
   * are in {@link PRESET_OWNED_ENGINE_KEYS} should be cleared by the caller so a
   * previously-selected universe doesn't leak into an inline/builtin selection.
   */
  engineOptions: Record<string, unknown>;
}

/**
 * Resolve a preset id to the concrete engine form, or `null` if the id is not a
 * vetted preset. Callers should reject/flag a `null` result rather than passing
 * an unvalidated string to the engine.
 */
export function resolvePreset(id: string): ResolvedPreset | null {
  const preset = DATA_PRESETS.find((p) => p.id === id);
  if (!preset) return null;
  return { dataSource: preset.dataSource, engineOptions: { ...preset.engineOptions } };
}

/**
 * Apply a resolved preset onto an existing engine_options object: set the
 * preset's keys and clear any stale preset-owned keys it doesn't define.
 * Returns a new object (does not mutate the input).
 */
export function applyPresetEngineOptions(
  existing: Record<string, unknown> | undefined | null,
  resolved: ResolvedPreset,
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...(existing ?? {}) };
  for (const key of PRESET_OWNED_ENGINE_KEYS) {
    delete next[key];
  }
  for (const [key, value] of Object.entries(resolved.engineOptions)) {
    next[key] = value;
  }
  return next;
}
