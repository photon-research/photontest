import { LanguageSupport, StreamLanguage, type StreamParser, type StringStream } from "@codemirror/language";
import { autocompletion } from "@codemirror/autocomplete";
import { ptsCompletionSource } from "./photontest-pts-complete";

const sectionRegex = /^(Portfolio|Parameters|Library|Template|Strategy|Settings|Data)\b/;
const keyRegex = /^([A-Za-z_]\w*)(?=\s*:)/;
const metaRegex = /^#(sum|rank|avg|count)\b/i;
const commentRegex = /^#(?!sum\b|rank\b|avg\b|count\b).*/i;
const numberRegex = /^-?\d+(\.\d+)?/;

interface PtsState {
  inSection: boolean;
}

const parser: StreamParser<PtsState> = {
  startState: () => ({ inSection: false }),
  token(stream, state) {
    if (stream.sol()) {
      if (stream.match(sectionRegex)) {
        state.inSection = true;
        return "keyword";
      }
      if (stream.match(commentRegex)) return "comment";
    }
    if (stream.eatSpace()) return null;
    if (stream.match(metaRegex)) return "meta";
    if (stream.match(commentRegex)) return "comment";
    if (stream.match(keyRegex)) return "propertyName";
    if (stream.match(numberRegex)) return "number";
    stream.next();
    return null;
  },
};

export interface PtsToken {
  text: string;
  tag: string | null;
}

export function tokenizePts(text: string): PtsToken[] {
  const lang = StreamLanguage.define(parser);
  const tokens: PtsToken[] = [];
  const lines = text.split("\n");
  const state = parser.startState?.(0) ?? { inSection: false };
  for (const line of lines) {
    let pos = 0;
    const stream = {
      _line: line,
      _pos: pos,
      sol() { return this._pos === 0; },
      eol() { return this._pos >= this._line.length; },
      peek() { return this._line.charAt(this._pos) || undefined; },
      next() { return this._line.charAt(this._pos++); },
      eat(ch: string | RegExp) {
        if (typeof ch === "string") {
          if (this._line.charAt(this._pos) === ch) { this._pos++; return ch; }
          return undefined;
        }
        const m = ch.exec(this._line.slice(this._pos));
        if (m && m.index === 0) { this._pos += m[0].length; return m[0]; }
        return undefined;
      },
      eatSpace() {
        const start = this._pos;
        while (this._pos < this._line.length && /\s/.test(this._line[this._pos])) this._pos++;
        return this._pos > start;
      },
      match(pattern: RegExp, consume = true) {
        const m = pattern.exec(this._line.slice(this._pos));
        if (m && m.index === 0) {
          if (consume) this._pos += m[0].length;
          return m;
        }
        return null;
      },
      current() { return this._line.slice(pos, this._pos); },
      skipToEnd() { this._pos = this._line.length; },
      pos: 0,
    };
    while (!stream.eol()) {
      const start = stream._pos;
      const tag = parser.token(stream as unknown as StringStream, state);
      const text = stream._line.slice(start, stream._pos);
      if (text && text.trim()) tokens.push({ text: text.trim(), tag: tag ?? null });
    }
  }
  void lang;
  return tokens;
}

export function photontestPtsLang(): LanguageSupport {
  return new LanguageSupport(StreamLanguage.define(parser), [
    autocompletion({ override: [ptsCompletionSource] }),
  ]);
}
