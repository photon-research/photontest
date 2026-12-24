// The colour of each strategy of a script: a slot by name, taken when the name is first seen and kept, so a strategy
// looks the same on every chart, tab and run of its script, with or without a benchmark.

import { useCallback, useEffect } from "react";
import { paletteFor } from "@/constants/seriesPalette";
import { useCompareStore } from "@/stores/compareStore";
import { useSettingsStore } from "@/stores/settingsStore";

/** `script`: the portfolio the strategies belong to (joined ids when a table shows several). */
export function useStrategyColors(script: string, names: string[]): (name: string) => string {
  const palette = paletteFor(useSettingsStore((s) => s.colorBlindSafe));
  const slots = useCompareStore((s) => s.strategyColors[script]);
  const key = names.join("\u0000");
  useEffect(() => { useCompareStore.getState().assignStrategyColors(script, names); }, [script, key]); // eslint-disable-line react-hooks/exhaustive-deps
  return useCallback(
    // Before the slots are taken, the place in the list: a new script takes them in that order.
    (name: string) => palette[(slots?.[name] ?? Math.max(names.indexOf(name), 0)) % palette.length],
    [palette, slots, key], // eslint-disable-line react-hooks/exhaustive-deps
  );
}
