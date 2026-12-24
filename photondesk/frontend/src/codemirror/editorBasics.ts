import { closeBrackets, closeBracketsKeymap } from "@codemirror/autocomplete";
import { history, historyKeymap } from "@codemirror/commands";
import { search, searchKeymap } from "@codemirror/search";
import type { Extension } from "@codemirror/state";
import { EditorView, keymap } from "@codemirror/view";

interface EditorBasicsOptions {
  /** What a screen reader calls the box. */
  label?: string;
  search?: boolean;
}

export function editorBasics(options: EditorBasicsOptions = {}): Extension[] {
  const includeSearch = options.search ?? true;
  return [
    EditorView.contentAttributes.of({ "aria-label": options.label ?? "Script", tabindex: "0" }),
    history(),
    ...(includeSearch ? [search()] : []),
    closeBrackets(),
    keymap.of([
      ...historyKeymap,
      ...(includeSearch ? searchKeymap : []),
      ...closeBracketsKeymap,
    ]),
  ];
}
