// frontend/src/utils/sweepSort.ts
//
// Shared sort for sweep run results so the results TABLE and any consumer that
// needs the same on-screen ordering (e.g. Compare-Top-N in SweepResultsTab)
// agree on which run is "first". Missing metric values sink to the bottom
// regardless of direction.

import type { SweepRunResult } from "@/types/sweep";

export function sortSweepRuns(
  runs: SweepRunResult[],
  sortBy: string,
  sortAscending: boolean,
): SweepRunResult[] {
  return [...runs].sort((a, b) => {
    const aVal = a.metrics?.[sortBy] ?? (sortAscending ? Infinity : -Infinity);
    const bVal = b.metrics?.[sortBy] ?? (sortAscending ? Infinity : -Infinity);
    return sortAscending ? aVal - bVal : bVal - aVal;
  });
}
