import type {
  CompletionContext,
  CompletionResult,
  Completion,
} from "@codemirror/autocomplete";
import { loadEngineOptionsSchema } from "@/api/engineOptions";
import type { EngineOptionField } from "@/types/engineOptions";

/**
 * JSON-schema-aware completion for the PortfolioConfig shape edited in the Raw
 * JSON editor. `@codemirror/lang-json` ships parsing/linting but NO schema
 * completion, so this adds object-key completion scoped to the enclosing
 * object: portfolio keys at the root, strategy keys inside `strategies[]`,
 * engine-option keys inside `engine_options`. Portfolio and strategy keys mirror
 * `types/portfolio.ts`; engine-option keys come from `/api/engine-options/schema`.
 */

export interface SchemaKeyDef {
  name: string;
  detail?: string;
}

const PORTFOLIO_KEYS: SchemaKeyDef[] = [
  { name: "name", detail: "string" },
  { name: "description", detail: "string" },
  { name: "strategies", detail: "Strategy[]" },
  { name: "initial_capital", detail: "number" },
  { name: "data_source", detail: "string" },
  { name: "benchmark_source", detail: "string | null" },
  { name: "start_date", detail: "YYYY-MM-DD" },
  { name: "end_date", detail: "YYYY-MM-DD" },
  { name: "engine_options", detail: "object" },
  { name: "tags", detail: "string[]" },
];

const STRATEGY_KEYS: SchemaKeyDef[] = [
  { name: "name", detail: "string" },
  { name: "position_mode", detail: '"orders" | "target"' },
  { name: "side", detail: '"long" | "short"' },
  { name: "entry_setup", detail: "expression" },
  { name: "exit_rule", detail: "expression" },
  { name: "setup_score", detail: "expression | null" },
  { name: "max_positions", detail: "number" },
  { name: "max_setups", detail: "number" },
  { name: "qty_type", detail: '"percent" | "weight" | "fraction" | "money" | "value" | "shares"' },
  { name: "quantity", detail: "number" },
  { name: "quantity_expr", detail: "expression | null" },
  { name: "exit_qty", detail: "fraction expression | null" },
  { name: "exit_limit_qty", detail: "fraction expression | null" },
  { name: "exit_stop_qty", detail: "fraction expression | null" },
  { name: "entry_score", detail: "expression | null" },
  { name: "qty_final", detail: "absolute-shares expression | null" },
  { name: "slippage", detail: "expression | null" },
  { name: "indicators", detail: "string[]" },
  { name: "group", detail: "string | null" },
  { name: "entry_limit", detail: "expression | null" },
  { name: "entry_stop", detail: "expression | null" },
  { name: "exit_limit", detail: "expression | null" },
  { name: "exit_stop", detail: "expression | null" },
];

export const PORTFOLIO_SCHEMA_KEYS = PORTFOLIO_KEYS.map((k) => k.name);
export const STRATEGY_SCHEMA_KEYS = STRATEGY_KEYS.map((k) => k.name);

type JsonScope = "portfolio" | "strategy" | "engine_options" | "unknown";

interface ScopeFrame {
  /** The container opener: '{' for object, '[' for array. */
  bracket: "{" | "[";
  /** The property key that introduced this container (e.g. "strategies"). */
  key: string | null;
}

/**
 * Scan `text` (everything before the cursor) to find:
 *  - whether the cursor is inside a JSON string literal, and
 *  - the stack of open object/array containers with the key that opened each.
 * Returns null `cursorString` info plus the open-frame stack.
 */
function scanJson(text: string): { inString: boolean; stack: ScopeFrame[] } {
  const stack: ScopeFrame[] = [];
  let inString = false;
  let escaped = false;
  // Track the most recent string token and pending key at the current level.
  let lastString: string | null = null;
  let pendingKey: string | null = null;
  let sawColon = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
      // Capture the string content for key/value detection.
      let j = i + 1;
      let esc = false;
      let buf = "";
      while (j < text.length) {
        const c = text[j];
        if (esc) {
          buf += c;
          esc = false;
        } else if (c === "\\") {
          esc = true;
        } else if (c === '"') {
          break;
        } else {
          buf += c;
        }
        j++;
      }
      if (j >= text.length) {
        // Unterminated string runs to the cursor → we are inside a string.
        return { inString: true, stack };
      }
      lastString = buf;
      i = j; // jump to the closing quote
      inString = false;
      continue;
    }
    if (ch === ":") {
      sawColon = true;
      pendingKey = lastString;
      lastString = null;
      continue;
    }
    if (ch === "{" || ch === "[") {
      stack.push({ bracket: ch, key: sawColon ? pendingKey : null });
      sawColon = false;
      pendingKey = null;
      lastString = null;
      continue;
    }
    if (ch === "}" || ch === "]") {
      stack.pop();
      sawColon = false;
      pendingKey = null;
      lastString = null;
      continue;
    }
    if (ch === ",") {
      sawColon = false;
      pendingKey = null;
      lastString = null;
    }
  }
  return { inString, stack };
}

/** Determine the schema scope from the open-frame stack. */
function scopeFromStack(stack: ScopeFrame[]): JsonScope {
  // Innermost object frame governs which keys are valid.
  for (let i = stack.length - 1; i >= 0; i--) {
    const frame = stack[i];
    if (frame.bracket !== "{") continue;
    if (frame.key === "engine_options") return "engine_options";
    // An object directly inside the strategies array.
    if (frame.key === "strategies") return "strategy";
    const parent = stack[i - 1];
    if (parent && parent.bracket === "[" && parent.key === "strategies") {
      return "strategy";
    }
    // Outermost object with no introducing key → portfolio root.
    if (frame.key === null && i === 0) return "portfolio";
    return "unknown";
  }
  return "portfolio";
}

function engineOptionKey(field: EngineOptionField): SchemaKeyDef {
  return {
    name: field.key,
    detail: field.options ? field.options.map((o) => `"${o}"`).join(" | ") : field.control,
  };
}

function keysFor(scope: JsonScope): SchemaKeyDef[] {
  switch (scope) {
    case "strategy":
      return STRATEGY_KEYS;
    case "portfolio":
      return PORTFOLIO_KEYS;
    default:
      return [];
  }
}

export function portfolioJsonCompletionSource(
  context: CompletionContext,
): CompletionResult | null | Promise<CompletionResult | null> {
  const { state, pos } = context;
  const before = state.doc.sliceString(0, pos);
  // The stack is computed from the text BEFORE any open key-quote on this line,
  // so an unterminated key string ("ini) doesn't corrupt the container scope.
  const { stack } = scanJson(before);

  // Determine whether the cursor sits in a KEY position vs a VALUE position.
  // We only complete object keys. A value position is "after a colon at this
  // level without an intervening comma/brace".
  const lineStart = state.doc.lineAt(pos).from;
  const lineBefore = state.doc.sliceString(lineStart, pos);
  // If the current line already has a `"key":` to the left, we're in a value.
  if (/:\s*[^,{}[\]]*$/.test(lineBefore)) return null;

  const scope = scopeFromStack(stack);
  if (scope === "engine_options") {
    return loadEngineOptionsSchema().then(
      (fields) => keyCompletions(context, fields.map(engineOptionKey)),
      () => null,
    );
  }
  return keyCompletions(context, keysFor(scope));
}

function keyCompletions(context: CompletionContext, keys: SchemaKeyDef[]): CompletionResult | null {
  if (keys.length === 0) return null;
  const { pos } = context;

  // Match the partial key being typed (inside an opening quote or bare).
  const word = context.matchBefore(/"?[\w_]*/);
  const rawText = (word?.text ?? "").replace(/^"/, "");
  const from = word?.from ?? pos;
  // Whether the user already opened a quote (so we don't double it).
  const hasOpenQuote = (word?.text ?? "").startsWith('"');

  const lower = rawText.toLowerCase();
  const options: Completion[] = keys
    .filter((k) => !rawText || k.name.toLowerCase().startsWith(lower))
    .map((k) => ({
      label: hasOpenQuote ? k.name : `"${k.name}"`,
      apply: hasOpenQuote ? `${k.name}": ` : `"${k.name}": `,
      type: "property",
      detail: k.detail,
    }));

  if (options.length === 0) return null;
  return { from, options, validFor: /^"?[\w_]*$/ };
}
