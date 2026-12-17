/**
 * Inline data-source input validation (X19).
 *
 * The Data picker accepts a free-form `data_source` string. The engine accepts
 * three shapes (see docs/data/DATA_SOURCES.md):
 *   - `demo_etf` — the built-in, no-network smoke dataset.
 *   - A local file path (csv/parquet, resolved server-side).
 *   - A provider-prefixed inline symbol list, e.g. `flexdata:AAPL,MSFT`,
 *     `yfinance:SPY`, `binancevision:um`.
 *
 * This validates the *shape* before commit so we never push obviously-malformed
 * input (unknown provider, empty symbol list, illegal symbol chars) into a run
 * config. Path/builtin resolution stays server-side at run time.
 */

/** Provider ids that accept a `provider:symbols` inline form. */
export const INLINE_PROVIDERS = ["flexdata", "yfinance", "binancevision"] as const;

/**
 * The built-in, no-network **sample** dataset shipped for offline smoke runs.
 * Surfaced to the user as "sample data" (X30) with a switch-to-real-data CTA.
 */
export const DEMO_DATA_SOURCE = "demo_etf";

/** Built-in data sources that need no provider prefix or path. */
const BUILTIN_SOURCES = new Set([DEMO_DATA_SOURCE]);

/**
 * Is `value` the built-in demo (sample) dataset? Centralizes the check so the
 * "sample data" label and switch-to-real-data CTA (X30) agree everywhere.
 */
export function isDemoDataSource(value: string | null | undefined): boolean {
  return (value ?? "").trim() === DEMO_DATA_SOURCE;
}

/** Symbol tokens: tickers, universe names, dotted/hyphenated pairs (e.g. BTC-USD). */
const SYMBOL_TOKEN = /^[A-Za-z0-9._/-]+$/;

export interface DataSourceValidation {
  ok: boolean;
  /** The normalized (trimmed) value to commit when `ok`. */
  value: string;
  /** Human-readable failure reason when `!ok`. */
  error?: string;
}

export function validateDataSourceInput(raw: string): DataSourceValidation {
  const value = (raw ?? "").trim();
  if (!value) {
    return { ok: false, value, error: "Enter a data source." };
  }

  if (BUILTIN_SOURCES.has(value)) {
    return { ok: true, value };
  }

  // Provider-prefixed inline form: `provider:symbols`.
  const colon = value.indexOf(":");
  if (colon > 0) {
    const prefix = value.slice(0, colon).toLowerCase();
    const known = INLINE_PROVIDERS as readonly string[];
    if (known.includes(prefix)) {
      const symbols = value.slice(colon + 1).trim();
      if (!symbols) {
        return {
          ok: false,
          value,
          error: `Add a symbol after "${prefix}:" (e.g. ${prefix}:AAPL).`,
        };
      }
      const tokens = symbols.split(",").map((s) => s.trim());
      if (tokens.some((t) => !t || !SYMBOL_TOKEN.test(t))) {
        return {
          ok: false,
          value,
          error: "Symbols may contain only letters, digits, . _ - / and commas.",
        };
      }
      return { ok: true, value };
    }
    // A drive-letter / scheme-like prefix that isn't a known provider. Treat a
    // bare `something:rest` as an unknown provider (paths use slashes).
    if (!value.includes("/") && !value.includes("\\")) {
      return {
        ok: false,
        value,
        error: `Unknown provider "${prefix}". Use one of: ${INLINE_PROVIDERS.join(", ")}, a file path, or demo_etf.`,
      };
    }
  }

  // Otherwise treat it as a local path / catalog-resolvable string; the server
  // validates existence + access at run time.
  return { ok: true, value };
}
