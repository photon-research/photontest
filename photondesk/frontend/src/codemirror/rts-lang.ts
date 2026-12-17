// RealTest script (.rts) highlighting and the script's own structure: which
// section a line is in, and the names the script defines.

import { LanguageSupport, StreamLanguage, type StreamParser } from "@codemirror/language";

/** Section keywords (rts_import._KNOWN_TOP_SECTIONS). */
export const RTS_SECTIONS = new Set([
  "benchmark", "charts", "combined", "data", "datavaluefile", "eventlist", "eventlists", "graphs",
  "import", "library", "notes", "optimize", "optimizesettings", "orders", "ordersettings",
  "parameters", "pyramiding", "results", "scan", "scansettings", "sessions", "settings",
  "statsgroup", "stratdata", "strategy", "template", "testdata", "testsettings", "testscan",
  "tradelist", "trades",
]);

const HEADER = /^([A-Za-z_]\w*)\s*:/;
const KEY = /^[A-Za-z_][\w.]*(?=\s*:)/;
const WORD = /^[A-Za-z_][\w.]*/;
const NUMBER = /^\d+(\.\d+)?|^\.\d+/;
const LOGIC = /^(and|or|not)\b/i;
const ORDER_ATTRIBUTE = /^\{\s*[A-Za-z]\w*\s*:/; // {TIF: Day} is kept, not a comment

interface RtsState {
  comment: null | "block" | "brace";
  /** Inside a header line, after the colon: the name of a strategy/template/group. */
  headerValue: boolean;
  /** Inside the Notes section: free text. */
  notes: boolean;
  /** After the item's colon on this line: a formula or value. */
  value: boolean;
}

const parser: StreamParser<RtsState> = {
  name: "rts",
  startState: () => ({ comment: null, headerValue: false, notes: false, value: false }),
  token(stream, state) {
    if (stream.sol()) {
      state.headerValue = false;
      state.value = false;
    }
    if (state.comment === "block") {
      if (stream.skipTo("*/")) { stream.match("*/"); state.comment = null; } else stream.skipToEnd();
      return "blockComment";
    }
    if (state.comment === "brace") {
      if (stream.skipTo("}")) { stream.next(); state.comment = null; } else stream.skipToEnd();
      return "blockComment";
    }
    if (stream.sol() && stream.column() === 0) {
      const header = stream.match(HEADER, false) as RegExpMatchArray | null;
      if (header && RTS_SECTIONS.has(header[1].toLowerCase())) {
        stream.match(WORD);
        state.headerValue = true;
        state.notes = header[1].toLowerCase() === "notes";
        return "keyword";
      }
    }
    if (stream.eatSpace()) return null;
    if (stream.match("//")) { stream.skipToEnd(); return "lineComment"; }
    if (stream.match("/*")) { state.comment = "block"; return "blockComment"; }
    if (stream.peek() === "{") {
      if (stream.match(ORDER_ATTRIBUTE, false)) { stream.next(); return "meta"; }
      stream.next();
      state.comment = "brace";
      return "blockComment";
    }
    if (state.notes && !state.headerValue) { stream.skipToEnd(); return "comment"; }
    if (stream.peek() === ":") {
      stream.next();
      state.value = true;
      return "punctuation";
    }
    if (state.headerValue) { stream.match(/^[^:/{]+/); return "labelName"; }
    if (!state.value && stream.match(KEY)) return "propertyName";
    if (stream.peek() === '"') { stream.next(); stream.skipTo('"') ? stream.next() : stream.skipToEnd(); return "string"; }
    if (stream.match(NUMBER)) return "number";
    if (stream.match(LOGIC)) return "operatorKeyword";
    if (stream.match(/^#[A-Za-z]\w*/)) return "keyword";
    if (stream.match(/^[$~@?][\w.?]*/)) return "atom";
    if (stream.match(WORD)) {
      return stream.match(/^\s*\(/, false) ? "variableName.function" : "variableName";
    }
    if (stream.match(/^[<>=!]=?|^[-+*/]/)) return "operator";
    stream.next();
    return null;
  },
  languageData: { commentTokens: { line: "//", block: { open: "/*", close: "*/" } } },
};

export const rtsLanguage = StreamLanguage.define(parser);

export function rtsLang(): LanguageSupport {
  return new LanguageSupport(rtsLanguage);
}

/** Lower-case section keyword a line opens, else null (headers start at column 0). */
export function headerOf(line: string): string | null {
  const m = HEADER.exec(line);
  return m && RTS_SECTIONS.has(m[1].toLowerCase()) ? m[1].toLowerCase() : null;
}

/** The section (lower case) that line `lineNumber` (1-based) belongs to. */
export function sectionAt(lines: string[], lineNumber: number): string | null {
  for (let i = Math.min(lineNumber, lines.length) - 1; i >= 0; i--) {
    const header = headerOf(lines[i]);
    if (header) return header;
  }
  return null;
}

export interface ScriptName {
  name: string;
  /** "Data item", "Strategy", … */
  kind: string;
  /** The item's formula, for a Data/Library/Parameters item. */
  value?: string;
}

const OWN_ITEM_SECTIONS: Record<string, string> = {
  data: "Data item",
  library: "Library item",
  parameters: "Parameter",
  stratdata: "StratData item",
  testdata: "TestData item",
};
const NAMED_SECTIONS: Record<string, string> = {
  strategy: "Strategy",
  template: "Template",
  statsgroup: "StatsGroup",
  benchmark: "Benchmark",
};

/** The names a script defines: its Data/Library/Parameters items and its strategies and groups. */
export function scriptNames(text: string): ScriptName[] {
  const names = new Map<string, ScriptName>();
  let section: string | null = null;
  for (const raw of text.split("\n")) {
    const line = raw.replace(/\/\/.*$/, "");
    const header = headerOf(line);
    if (header) {
      section = header;
      const kind = NAMED_SECTIONS[header];
      const value = line.slice(line.indexOf(":") + 1).replace(/\s+/g, "");
      if (kind && value && !names.has(value.toLowerCase())) names.set(value.toLowerCase(), { name: value, kind });
      continue;
    }
    const kind = section ? OWN_ITEM_SECTIONS[section] : undefined;
    if (!kind) continue;
    const m = /^\s*([A-Za-z_][\w.]*)\s*:\s*(.*)$/.exec(line);
    if (m && !names.has(m[1].toLowerCase())) names.set(m[1].toLowerCase(), { name: m[1], kind, value: m[2].trim() });
  }
  return [...names.values()];
}

/** How many strategies the script defines (for the problems header). */
export function strategyCount(text: string): number {
  return text.split("\n").filter((line) => headerOf(line) === "strategy").length;
}
