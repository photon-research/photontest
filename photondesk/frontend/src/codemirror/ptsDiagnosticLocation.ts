import type { SessionDiagnostic } from "@/types/session";

/**
 * Map a validation diagnostic (whose `path` is a config-path like
 * `strategies[0].entry_setup`, `initial_capital`, or `name`) to a 1-based line
 * number in the .pts source text, so the diagnostic can be made click-to-jump.
 *
 * The validator does not carry source line numbers (`ConfigNote` has no line),
 * so we resolve heuristically by locating the matching `Strategy:` block and
 * then the field key within it. Returns null if it cannot be located.
 */

/** config-path field name (snake_case) -> PTS source key (title-case). */
const CONFIG_KEY_TO_PTS_KEY: Record<string, string> = {
  // portfolio
  initial_capital: "Capital",
  data_source: "Data",
  benchmark_source: "Benchmark",
  start_date: "StartDate",
  end_date: "EndDate",
  description: "Description",
  tags: "Tags",
  // strategy
  side: "Side",
  entry_setup: "EntrySetup",
  exit_rule: "ExitRule",
  entry_limit: "EntryLimit",
  entry_stop: "EntryStop",
  entry_time: "EntryTime",
  exit_limit: "ExitLimit",
  exit_stop: "ExitStop",
  exit_time: "ExitTime",
  limit_extra: "LimitExtra",
  setup_score: "SetupScore",
  max_positions: "MaxPositions",
  max_setups: "MaxSetups",
  qty_type: "QtyType",
  quantity_expr: "QuantityExpr",
  slippage: "Slippage",
  setup_skip: "SetupSkip",
  group: "Group",
  indicators: "Indicators",
  strategy_type: "StrategyType",
};

const STRATEGY_HEADER = /^\s*Strategy\s*:/i;

/** Title-case the trailing segment of a snake_case path component as a fallback key. */
function ptsKeyFor(configKey: string): string | null {
  if (configKey in CONFIG_KEY_TO_PTS_KEY) return CONFIG_KEY_TO_PTS_KEY[configKey];
  return null;
}

/** Find the 1-based source line of the nth (0-based) `Strategy:` header. */
function strategyHeaderLine(lines: string[], index: number): number | null {
  let seen = -1;
  for (let i = 0; i < lines.length; i++) {
    if (STRATEGY_HEADER.test(lines[i])) {
      seen++;
      if (seen === index) return i + 1;
    }
  }
  return null;
}

/** Find a `Key:` field line at or after `startLine` (1-based), before the next section header. */
function fieldLineAfter(lines: string[], startLine: number, ptsKey: string): number | null {
  const keyRegex = new RegExp(`^\\s+${ptsKey}\\s*:`, "i");
  const sectionRegex = /^[A-Za-z_]\w*\s*:/;
  for (let i = startLine; i < lines.length; i++) {
    const line = lines[i];
    // Stop at the next non-indented section header.
    if (i > startLine - 1 && sectionRegex.test(line) && !/^\s/.test(line)) break;
    if (keyRegex.test(line)) return i + 1;
  }
  return null;
}

export function ptsDiagnosticLine(
  sourceText: string,
  diagnostic: SessionDiagnostic,
): number | null {
  const path = (diagnostic.path ?? "").trim();
  if (!path) return null;
  const lines = sourceText.split("\n");

  const stratMatch = /^strategies\[(\d+)\]/.exec(path);
  if (stratMatch) {
    const idx = Number(stratMatch[1]);
    const headerLine = strategyHeaderLine(lines, idx);
    if (headerLine === null) return null;
    const rest = path.slice(stratMatch[0].length).replace(/^\./, "");
    if (!rest) return headerLine; // bare strategies[i] -> the header
    const ptsKey = ptsKeyFor(rest);
    if (!ptsKey) return null;
    return fieldLineAfter(lines, headerLine, ptsKey);
  }

  // Top-level portfolio fields.
  if (path === "name" || path === "strategies") {
    // Point at the Portfolio header (or the first line if absent).
    for (let i = 0; i < lines.length; i++) {
      if (/^\s*Portfolio\s*:/i.test(lines[i])) return i + 1;
    }
    return 1;
  }
  const ptsKey = ptsKeyFor(path);
  if (ptsKey) {
    return fieldLineAfter(lines, 1, ptsKey);
  }
  return null;
}
