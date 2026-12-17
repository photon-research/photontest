import {
  LanguageSupport,
  StreamLanguage,
  type StreamParser,
} from "@codemirror/language";
import {
  autocompletion,
  type CompletionContext,
  type Completion,
} from "@codemirror/autocomplete";
import { getCompletions } from "@/api/completions";

const PRICE_VARS = ["O", "H", "L", "C", "V"];
const POSITION_VARS = ["bars_held", "fill_price", "is_exit"];
const BAR_CONTEXT_VARS = ["BarNum", "EndOfDay", "SessionStart", "BarDate"];
const ALL_VARS = [...PRICE_VARS, ...POSITION_VARS, ...BAR_CONTEXT_VARS];

const FUNCTIONS = [
  { name: "MA", args: "(period)", desc: "Moving Average" },
  { name: "EMA", args: "(period)", desc: "Exponential MA" },
  { name: "SMA", args: "(period)", desc: "Simple MA" },
  { name: "RSI", args: "(period)", desc: "Relative Strength Index" },
  { name: "ATR", args: "(period)", desc: "Average True Range" },
  { name: "ROC", args: "(period)", desc: "Rate of Change" },
  { name: "ADX", args: "(period)", desc: "Average Directional Index" },
  { name: "MACD", args: "(fast, slow)", desc: "MACD line" },
  { name: "Highest", args: "(series, period)", desc: "Highest value" },
  { name: "Lowest", args: "(series, period)", desc: "Lowest value" },
  { name: "BBTOP", args: "(period, mult)", desc: "Bollinger top" },
  { name: "BBMID", args: "(period, mult)", desc: "Bollinger mid" },
  { name: "BBBOT", args: "(period, mult)", desc: "Bollinger bottom" },
  { name: "VWMA", args: "(period)", desc: "Volume-Weighted MA" },
  { name: "WMA", args: "(period)", desc: "Weighted MA" },
  { name: "DEMA", args: "(period)", desc: "Double EMA" },
  { name: "TEMA", args: "(period)", desc: "Triple EMA" },
  { name: "Cross", args: "(a, b)", desc: "Crossover" },
  { name: "CountTrue", args: "(cond, n)", desc: "Count true in n bars" },
  { name: "TrueInRow", args: "(cond, n)", desc: "True for n consecutive bars" },
  { name: "IF", args: "(cond, t, f)", desc: "Conditional (vectorized)" },
];

const INDICATOR_PATTERNS = [
  "ma_", "ema_", "sma_", "rsi_", "atr_", "roc_", "adx_",
  "macd_", "macds_", "macdh_", "bbtop_", "bbmid_", "bbbot_",
  "bbpct_", "bbwidth_", "highest_", "lowest_", "obv_",
  "ma_volume_", "ma_dollar_", "vwma_", "wma_", "dema_", "tema_",
  "stoc_", "di_plus_", "di_minus_", "stddev_", "slope_",
  "percentrank_", "correl_", "median_", "vol_rank_",
  "since_high_", "since_low_",
];

const FUNC_NAMES = FUNCTIONS.map((f) => f.name);

const funcRegex = new RegExp(`^(${FUNC_NAMES.join("|")})\\b`, "i");
const varRegex = new RegExp(`^(${ALL_VARS.join("|")})\\b`);
const indicatorRegex = /^[a-z][a-z_]*_\d+[a-z0-9_]*/;
const numberRegex = /^-?\d+(\.\d+)?/;
const operatorRegex = /^(>=|<=|==|!=|\*\*|[><=!&|+\-*/%])/;
const bracketRefRegex = /^\[\d+\]/;

const parser: StreamParser<null> = {
  startState: () => null,
  token(stream) {
    if (stream.eatSpace()) return null;
    if (stream.match(numberRegex)) return "number";
    if (stream.match(funcRegex)) return "keyword";
    if (stream.match(varRegex)) return "variableName";
    if (stream.match(indicatorRegex)) return "variableName.special";
    if (stream.match(bracketRefRegex)) return "number";
    if (stream.match(/^#[a-z]+/)) return "meta";
    if (stream.match(operatorRegex)) return "operator";
    if (stream.eat("(") || stream.eat(")") || stream.eat(",")) return "punctuation";
    stream.next();
    return null;
  },
};

/**
 * Get autocomplete completions for a given prefix text.
 * Exported for testing and internal use.
 */
export function photontestCompletions(prefix: string): Completion[] {
  const lowerPrefix = prefix.toLowerCase();
  const completions: Completion[] = [];

  for (const v of ALL_VARS) {
    if (!prefix || v.toLowerCase().startsWith(lowerPrefix)) {
      completions.push({ label: v, type: "variable" });
    }
  }

  for (const f of FUNCTIONS) {
    if (!prefix || f.name.toLowerCase().startsWith(lowerPrefix)) {
      completions.push({
        label: f.name,
        type: "function",
        detail: f.args,
        info: f.desc,
      });
    }
  }

  for (const pat of INDICATOR_PATTERNS) {
    if (!prefix || pat.startsWith(lowerPrefix)) {
      const example = `${pat}20`;
      completions.push({ label: example, type: "variable", detail: "indicator" });
    }
  }

  return completions;
}

let debounceTimer: ReturnType<typeof setTimeout> | null = null;
let cachedCompletions: Completion[] | null = null;
let cachedPrefix = "";

/**
 * Reusable PhotonTest expression completion source.
 *
 * Exported so PTS-aware editors (which only want expression completions inside
 * expression-valued fields) can compose it without re-implementing the
 * local-first + debounced-remote logic. Used directly as the override source
 * for the standalone expression language (`photontestLang`).
 */
export async function expressionCompletionSource(context: CompletionContext) {
  const word = context.matchBefore(/[\w_#]+/);
  if (!word && !context.explicit) return null;
  const prefix = word?.text ?? "";
  const from = word?.from ?? context.pos;

  // Use local completions for instant response, then try backend
  const localOptions = photontestCompletions(prefix);

  // Debounced backend fetch
  if (prefix !== cachedPrefix) {
    cachedPrefix = prefix;
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(async () => {
      try {
        const remote = await getCompletions(prefix);
        cachedCompletions = remote.map((c) => ({
          label: c.label,
          type: c.kind === "function" ? "function" : "variable",
          detail: c.detail,
          apply: c.insert_text,
        }));
      } catch {
        // Fall back to local
      }
    }, 150);
  }

  const options = cachedCompletions && cachedPrefix === prefix ? cachedCompletions : localOptions;
  return { from, options, validFor: /^[\w_#]*$/ };
}

/**
 * Create a LanguageSupport for PhotonTest expressions.
 */
export function photontestLang(): LanguageSupport {
  const language = StreamLanguage.define(parser);
  return new LanguageSupport(language, [
    autocompletion({ override: [expressionCompletionSource] }),
  ]);
}
