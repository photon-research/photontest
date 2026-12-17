// RTS autocomplete and hover docs, driven by the language reference the
// backend reads from docs/RTS_LANGUAGE.md plus the script's own names.

import type { CompletionContext, CompletionResult, Completion } from "@codemirror/autocomplete";
import { hoverTooltip, type Tooltip } from "@codemirror/view";
import type { EditorState } from "@codemirror/state";
import type { RtsReference, RtsWord } from "@/types/rts";
import { scriptNames, sectionAt } from "./rts-lang";

const SETTINGS_SECTIONS = new Set(["settings", "testsettings", "scansettings", "optimizesettings", "ordersettings"]);

/** The item keys that belong in a section, if the guide lists them. */
export function itemsFor(ref: RtsReference, section: string | null): RtsWord[] {
  if (!section) return [];
  if (SETTINGS_SECTIONS.has(section)) return ref.items.settings;
  if (section === "import") return ref.items.import;
  if (section === "strategy" || section === "template" || section === "benchmark") return ref.items.strategy;
  if (section === "statsgroup" || section === "combined") return ref.items.group;
  return [];
}

type Place = "header" | "key" | "value";

/** Where the cursor is on its line: a section header, an item key, or a value/formula. */
export function placeAt(lineText: string, column: number): Place {
  const before = lineText.slice(0, column);
  if (/^[A-Za-z_]*$/.test(before)) return "header";
  if (/^\s+[A-Za-z_]*$/.test(before)) return "key";
  return "value";
}

function lines(state: EditorState): string[] {
  return state.doc.toString().split("\n");
}

export function rtsCompletionSource(getRef: () => RtsReference | null) {
  return (context: CompletionContext): CompletionResult | null => {
    const ref = getRef();
    const word = context.matchBefore(/[#A-Za-z_][\w.]*/);
    if (!word && !context.explicit) return null;
    const from = word ? word.from : context.pos;
    const line = context.state.doc.lineAt(context.pos);
    const place = placeAt(line.text, context.pos - line.from);
    const options: Completion[] = [];

    if (place === "header" && ref) {
      for (const s of ref.sections) {
        options.push({ label: `${s.name}:`, type: "keyword", info: s.doc, apply: `${s.name}: ` });
      }
    }
    if (place === "header" || place === "key") {
      if (ref) {
        const section = sectionAt(lines(context.state), line.number);
        for (const item of itemsFor(ref, section)) {
          options.push({ label: item.name, type: "property", info: item.doc, apply: `${item.name}: `, boost: place === "key" ? 1 : -1 });
        }
      }
      if (place === "key") return options.length ? { from, options, validFor: /^[\w.]*$/ } : null;
    }
    if (place === "value") {
      if (ref) {
        for (const f of ref.functions) {
          const isCross = f.name.startsWith("#");
          options.push({
            label: f.name,
            type: "function",
            detail: f.signature,
            info: f.doc,
            apply: isCross ? `${f.name} ` : `${f.name}(`,
          });
        }
        for (const f of ref.fields) options.push({ label: f.name, type: "variable", info: f.doc });
      }
      for (const own of scriptNames(context.state.doc.toString())) {
        options.push({
          label: own.name,
          type: own.kind === "Parameter" ? "constant" : "variable",
          detail: own.kind,
          info: own.value,
          boost: 2,
        });
      }
      for (const word of ["and", "or", "not"]) options.push({ label: word, type: "keyword" });
    }
    if (!options.length) return null;
    return { from, options, validFor: /^[#\w.]*$/ };
  };
}

export interface HoverDoc {
  title: string;
  signature?: string;
  doc: string;
}

/** What the word at `pos` means: a section, an item key, a function, a bar field or the script's own name. */
export function hoverDocAt(state: EditorState, pos: number, ref: RtsReference | null): { from: number; to: number; doc: HoverDoc } | null {
  const line = state.doc.lineAt(pos);
  const text = line.text;
  let start = pos - line.from;
  let end = start;
  while (start > 0 && /[#\w.]/.test(text[start - 1])) start--;
  while (end < text.length && /[\w.]/.test(text[end])) end++;
  if (start === end) return null;
  const word = text.slice(start, end);
  const key = word.toLowerCase();
  const from = line.from + start;
  const to = line.from + end;
  const afterColon = /^\s*:/.test(text.slice(end));
  const place = placeAt(text, start);
  const find = (words: RtsWord[]) => words.find((w) => w.name.toLowerCase() === key);

  if (ref) {
    if (place === "header" && afterColon) {
      const section = find(ref.sections);
      if (section) return { from, to, doc: { title: `${section.name}:`, doc: section.doc } };
    }
    if (place !== "value" && afterColon) {
      const item = find(itemsFor(ref, sectionAt(state.doc.toString().split("\n"), line.number)));
      if (item) return { from, to, doc: { title: item.name, doc: item.doc } };
    }
    if (place === "value") {
      const fn = find(ref.functions);
      if (fn) return { from, to, doc: { title: fn.name, signature: fn.signature, doc: fn.doc } };
    }
  }
  const own = scriptNames(state.doc.toString()).find((n) => n.name.toLowerCase() === key);
  if (own && place === "value") {
    return { from, to, doc: { title: own.name, doc: own.value ? `${own.kind}: ${own.value}` : own.kind } };
  }
  if (ref && place === "value") {
    const field = find(ref.fields);
    if (field) return { from, to, doc: { title: field.name, doc: field.doc } };
  }
  return null;
}

export function rtsHover(getRef: () => RtsReference | null) {
  return hoverTooltip((view, pos): Tooltip | null => {
    const found = hoverDocAt(view.state, pos, getRef());
    if (!found) return null;
    return {
      pos: found.from,
      end: found.to,
      above: true,
      create() {
        const dom = document.createElement("div");
        dom.className = "cm-rts-hover";
        dom.setAttribute("data-testid", "rts-hover");
        const title = document.createElement("div");
        title.className = "cm-rts-hover-title";
        title.textContent = found.doc.signature ?? found.doc.title;
        dom.appendChild(title);
        const body = document.createElement("div");
        body.className = "cm-rts-hover-doc";
        body.textContent = found.doc.doc;
        dom.appendChild(body);
        return { dom };
      },
    };
  });
}
