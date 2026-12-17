import { closeBrackets, closeBracketsKeymap } from "@codemirror/autocomplete";
import { history, historyKeymap } from "@codemirror/commands";
import { search, searchKeymap } from "@codemirror/search";
import type { Extension } from "@codemirror/state";
import { keymap } from "@codemirror/view";

interface EditorBasicsOptions {
  search?: boolean;
}

export function editorBasics(options: EditorBasicsOptions = {}): Extension[] {
  const includeSearch = options.search ?? true;
  return [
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
