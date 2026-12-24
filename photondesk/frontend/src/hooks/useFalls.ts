// The falls of the shown period: the table's numbers, and each fall as dates inside that period.

import { useMemo } from "react";
import { computeDrawdownStats } from "@/utils/normalize";
import { day, primaryCurveKey, type ResultWindow } from "@/utils/resultPeriod";
import { earned, growth } from "@/utils/returns";
import type { EquitySeries } from "@/types/run";

export function useFalls(series: EquitySeries | null, win: ResultWindow | null | undefined, onRange?: (range: [string, string]) => void) {
  // The period's growth, after the 100 it starts from: a fall can begin on its first bar.
  const shown = useMemo(() => {
    const key = series && primaryCurveKey(series.curves);
    if (!series || !key) return null;
    const from = win && !win.full ? win.i0 : 0;
    const to = win && !win.full ? win.i1 : series.dates.length - 1;
    const own = earned(series, key);
    const before = from > 0 ? 1 : 0;  // the bar before the period names the day its first fall began
    return { before, dates: series.dates.slice(from - before, to + 1), added: own.added, values: [...Array<number>(before).fill(100), ...growth(own, from, to)] };
  }, [series, win]);
  const stats = useMemo(() => (shown ? computeDrawdownStats(shown.dates, shown.values, shown.added) : null), [shown]);
  // A fall from the bar before the period starts at the period's first bar.
  const falls = useMemo(() => {
    if (!shown || !stats) return [];
    const { dates, before: first } = shown;
    const last = dates.length - 1;
    return stats.episodes.map((ep, i) => {
      const from = Math.max(ep.peakIdx, first);
      const to = ep.recoveryIdx ?? last;
      return { number: i + 1, start: dates[from], end: dates[to], whole: from === first && to === last };
    });
  }, [shown, stats]);
  /** Shows only the dates of a fall, by its number. */
  const pick = useMemo(
    () => onRange && falls.some((f) => !f.whole) ? (number: number) => {
      const fall = falls[number - 1];
      if (fall && !fall.whole) onRange([day(fall.start), day(fall.end)]);
    } : undefined,
    [falls, onRange],
  );
  return { stats, falls, pick };
}
