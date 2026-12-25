import { useMemo, useCallback } from "react";
import { fuzzyRank } from "@/utils/fuzzyRank";

export interface Command {
  id: string;
  label: string;
  action: () => void;
  shortcut?: string;
  keywords?: string[];
  category?: string;
  /** When present, selecting this command descends into a sub-list of
   *  commands instead of invoking `action` (e.g. "Go to session…"); it gets
   *  what is typed there. */
  submenu?: (typed: string) => Command[];
}

export function useCommandRegistry(commands: Command[]) {
  const search = useCallback(
    (query: string): Command[] => {
      if (!query.trim()) return commands;
      return fuzzyRank(query, commands, (cmd) => [cmd.label, ...(cmd.keywords ?? [])]).map(
        (r) => r.item,
      );
    },
    [commands],
  );

  return useMemo(() => ({ commands, search }), [commands, search]);
}
