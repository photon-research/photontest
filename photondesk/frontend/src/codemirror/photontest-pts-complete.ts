import type {
  CompletionContext,
  CompletionResult,
  Completion,
} from "@codemirror/autocomplete";
import { expressionCompletionSource } from "./photontest-lang";

/**
 * PTS-aware completion source.
 *
 * `photontestPtsLang()` is highlight-only; the expression language installs its
 * own completions privately. This module adds a NEW PTS-aware source that knows
 * the .pts grammar (sections / per-section field keys / aggregate directives)
 * and delegates to the shared {@link expressionCompletionSource} ONLY when the
 * cursor sits in the value of an expression-valued field (e.g. after
 * `EntrySetup:`). Mirrors the backend grammar in `photontest/pts_parser.py`.
 */

export const PTS_SECTIONS = [
  "Portfolio",
  "Parameters",
  "Library",
  "Template",
  "Strategy",
  "Settings",
  "Data",
] as const;

export type PtsSection =
  | "portfolio"
  | "parameters"
  | "library"
  | "template"
  | "strategy"
  | "settings"
  | "data";

export interface PtsFieldDef {
  /** Title-case key as written in .pts source. */
  name: string;
  /** Short description shown in the completion info popup. */
  desc?: string;
}

/**
 * Field keys per section, in title-case as they appear in .pts files. Mirrors
 * `_PORTFOLIO_FIELDS`, `_SETTINGS_FIELDS`/`_ENGINE_OPTION_FIELDS`, and
 * `_STRATEGY_FIELDS` in `photontest/pts_parser.py`. Template/Strategy share the
 * strategy field set (Template is a strategy prototype).
 */
const PORTFOLIO_FIELDS: PtsFieldDef[] = [
  { name: "Description", desc: "Free-text portfolio description" },
  { name: "Capital", desc: "Initial capital" },
  { name: "Data", desc: "Data source (e.g. flexdata:SPY,QQQ)" },
  { name: "Benchmark", desc: "Benchmark source" },
  { name: "StartDate", desc: "Backtest start (YYYY-MM-DD)" },
  { name: "EndDate", desc: "Backtest end (YYYY-MM-DD)" },
  { name: "Engine", desc: "Engine: protocol | photon" },
  { name: "AllocatorMode", desc: "Allocator mode (e.g. realtest)" },
  { name: "SharedCash", desc: "Share cash across strategies (true/false)" },
  { name: "Tags", desc: "Comma-separated tags" },
];

const STRATEGY_FIELDS: PtsFieldDef[] = [
  { name: "Side", desc: "Long | Short" },
  { name: "EntrySetup", desc: "Entry condition expression" },
  { name: "ExitRule", desc: "Exit condition expression" },
  { name: "EntryLimit", desc: "Entry limit-price expression" },
  { name: "EntryStop", desc: "Entry stop-price expression" },
  { name: "EntryTime", desc: "Entry time-of-day" },
  { name: "ExitLimit", desc: "Exit limit-price expression" },
  { name: "ExitStop", desc: "Exit stop-price expression" },
  { name: "ExitTime", desc: "Exit time-of-day" },
  { name: "LimitExtra", desc: "Limit-price extra expression" },
  { name: "SetupScore", desc: "Ranking score expression" },
  { name: "MaxPositions", desc: "Max concurrent positions" },
  { name: "MaxSetups", desc: "Max setups per bar" },
  { name: "QtyType", desc: "Quantity type (Percent | Shares)" },
  { name: "Quantity", desc: "Position size (e.g. 25%)" },
  { name: "QuantityExpr", desc: "Position-size expression" },
  { name: "Slippage", desc: "Slippage expression" },
  { name: "SetupSkip", desc: "Setup-skip expression" },
  { name: "Group", desc: "Group id" },
  { name: "Using", desc: "Template/base to inherit from" },
  { name: "Indicators", desc: "Comma-separated indicators" },
  { name: "StrategyType", desc: "Strategy type" },
  { name: "Vars", desc: "Local named expressions (indented block)" },
];

const SETTINGS_FIELDS: PtsFieldDef[] = [
  { name: "UseArrays", desc: "Vectorized arrays engine (true/false)" },
  { name: "Timeframe", desc: "Bar timeframe" },
  { name: "BarsPerSession", desc: "Bars per trading session" },
  { name: "TradingDaysPerYear", desc: "Trading days per year" },
  { name: "Universe", desc: "flexdata universe" },
  { name: "PriceOnMarket", desc: "Market price field" },
  { name: "GapAwareExits", desc: "Gap-aware exits (true/false)" },
  { name: "Dtype", desc: "Numeric dtype" },
  { name: "CommissionRate", desc: "Commission rate" },
  { name: "FeeModel", desc: "Fee model" },
  { name: "ParallelWorkers", desc: "Max parallel workers" },
  { name: "MaxNetExposure", desc: "Max net exposure" },
  { name: "MaxGrossExposure", desc: "Max gross exposure" },
];

export const PTS_FIELDS_BY_SECTION: Record<PtsSection, PtsFieldDef[]> = {
  portfolio: PORTFOLIO_FIELDS,
  strategy: STRATEGY_FIELDS,
  template: STRATEGY_FIELDS,
  settings: SETTINGS_FIELDS,
  // Parameters / Library / Data are free-form name: value blocks — no fixed keys.
  parameters: [],
  library: [],
  data: [],
};

/**
 * Lowercased field names whose VALUE is a PhotonTest expression. When the cursor
 * is in the value of one of these, delegate to {@link expressionCompletionSource}.
 * Mirrors the `str`-valued expression fields in `_STRATEGY_FIELDS`.
 */
export const PTS_EXPRESSION_FIELDS = new Set([
  "entrysetup",
  "exitrule",
  "entrylimit",
  "entrystop",
  "exitlimit",
  "exitstop",
  "limitextra",
  "setupscore",
  "quantityexpr",
  "slippage",
  "setupskip",
]);

const AGGREGATE_DIRECTIVES: Completion[] = [
  { label: "#sum", type: "keyword", info: "Sum aggregate over positions" },
  { label: "#rank", type: "keyword", info: "Rank aggregate (signed)" },
  { label: "#avg", type: "keyword", info: "Average aggregate over positions" },
  { label: "#count", type: "keyword", info: "Count aggregate over positions" },
];

const SECTION_REGEX = /^([A-Za-z_]\w*)\s*:/;

/**
 * Return the lowercased section name in effect at `pos`, or null if none yet.
 * A section header is a non-indented `Name:` line.
 */
export function currentPtsSection(doc: string, pos: number): PtsSection | null {
  const before = doc.slice(0, pos);
  const lines = before.split("\n");
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    if (/^\s/.test(line) || line.trim() === "") continue;
    const m = SECTION_REGEX.exec(line);
    if (m) {
      const name = m[1].toLowerCase();
      if (name in PTS_FIELDS_BY_SECTION) return name as PtsSection;
    }
  }
  return null;
}

function sectionCompletions(prefix: string): Completion[] {
  const lower = prefix.toLowerCase();
  return PTS_SECTIONS.filter(
    (s) => !prefix || s.toLowerCase().startsWith(lower),
  ).map((s) => ({ label: `${s}:`, type: "keyword" }));
}

function fieldCompletions(section: PtsSection, prefix: string): Completion[] {
  const lower = prefix.toLowerCase();
  return PTS_FIELDS_BY_SECTION[section]
    .filter((f) => !prefix || f.name.toLowerCase().startsWith(lower))
    .map((f) => ({
      label: `${f.name}:`,
      type: "property",
      info: f.desc,
    }));
}

export async function ptsCompletionSource(
  context: CompletionContext,
): Promise<CompletionResult | null> {
  const { state, pos } = context;
  const line = state.doc.lineAt(pos);
  const lineText = line.text;
  const col = pos - line.from;
  const beforeCursor = lineText.slice(0, col);

  // Aggregate directive: continuation line whose first non-space char is '#'.
  const directiveMatch = /^\s*(#\w*)$/.exec(beforeCursor);
  if (directiveMatch) {
    const word = context.matchBefore(/#\w*/);
    const from = word?.from ?? pos;
    const typed = directiveMatch[1].toLowerCase();
    const options = AGGREGATE_DIRECTIVES.filter((d) =>
      d.label.toLowerCase().startsWith(typed),
    );
    return options.length ? { from, options, validFor: /^#\w*$/ } : null;
  }

  // Inside a value: there is a "key:" before the cursor on this line.
  const colonIdx = beforeCursor.indexOf(":");
  if (colonIdx !== -1) {
    const key = beforeCursor.slice(0, colonIdx).trim().toLowerCase();
    if (PTS_EXPRESSION_FIELDS.has(key)) {
      // Delegate to the shared expression completion source.
      return expressionCompletionSource(context);
    }
    // Non-expression value (number/string/enum) — no completions for now.
    return null;
  }

  // Start of a (possibly indented) field/section key.
  const word = context.matchBefore(/[A-Za-z_]\w*/);
  if (!word && !context.explicit) return null;
  const prefix = word?.text ?? "";
  const from = word?.from ?? pos;

  // Non-indented line → section header.
  if (!/^\s/.test(beforeCursor)) {
    const options = sectionCompletions(prefix);
    return options.length ? { from, options, validFor: /^[A-Za-z_]\w*$/ } : null;
  }

  // Indented line → field key for the current section.
  const section = currentPtsSection(state.doc.toString(), pos);
  if (!section) return null;
  const options = fieldCompletions(section, prefix);
  return options.length ? { from, options, validFor: /^[A-Za-z_]\w*$/ } : null;
}
