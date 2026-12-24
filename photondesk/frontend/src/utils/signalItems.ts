import { headerOf, scriptNames } from "@/codemirror/rts-lang";

/** What the Signal report can read in a script: each strategy's SetupScore and EntrySetup, its Data and its Library items. */
export function signalItems(text: string): string[] {
  const written = new Map<string, Set<string>>();
  let section = "", owner = "";
  for (const line of text.split("\n")) {
    const header = headerOf(line);
    if (header) {
      section = header;
      owner = line.replace(/\/\/.*$/, "").slice(line.indexOf(":") + 1).replace(/\s+/g, "");
      if (section === "strategy") written.set(owner, new Set());
      continue;
    }
    const key = /^\s*(SetupScore|EntrySetup)\s*:/i.exec(line)?.[1].toLowerCase();
    if (key && section === "strategy") written.get(owner)?.add(key);
    // A strategy may take it from a template.
    if (key && section === "template") written.set("", (written.get("") ?? new Set()).add(key));
  }
  const shared = written.get("") ?? new Set<string>();
  written.delete("");
  const own = (key: string, label: string) => [...written].filter(([, keys]) => keys.has(key) || shared.has(key)).map(([name]) => `${name}.${label}`);
  return [
    ...own("setupscore", "SetupScore"), ...own("entrysetup", "EntrySetup"),
    ...scriptNames(text).filter((n) => n.kind === "Data item" || n.kind === "Library item").map((n) => n.name),
  ];
}
