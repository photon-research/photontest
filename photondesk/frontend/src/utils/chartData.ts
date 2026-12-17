// Table shapes for a chart's "Save data CSV". Charts build these from their
// full (not downsampled) series; ChartPanel turns them into a CSV file.

export type ChartCell = string | number | null;

export interface ChartTable {
  headers: string[];
  rows: ChartCell[][];
}

export interface XYSeries {
  name: string;
  x: readonly (string | number)[];
  y: readonly (number | null)[];
}

function compareX(a: string | number, b: string | number): number {
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0;
}

/**
 * Wide table for series sharing an x axis: the x column plus one column per
 * series, blank where a series has no value. One series keeps its own x order;
 * several series are merged on the union of x values, sorted ascending.
 */
export function wideTable(xHeader: string, series: readonly XYSeries[]): ChartTable {
  const xs: (string | number)[] = [];
  const seen = new Set<string | number>();
  const maps = series.map((s) => {
    const map = new Map<string | number, number | null>();
    s.x.forEach((x, i) => {
      map.set(x, s.y[i] ?? null);
      if (!seen.has(x)) {
        seen.add(x);
        xs.push(x);
      }
    });
    return map;
  });
  if (series.length > 1) xs.sort(compareX);
  return {
    headers: [xHeader, ...series.map((s) => s.name)],
    rows: xs.map((x) => [x, ...maps.map((m) => m.get(x) ?? null)]),
  };
}

/** Long table (series, x, y), one row per point: for series that do not share an x axis. */
export function longTable(xHeader: string, yHeader: string, series: readonly XYSeries[]): ChartTable {
  const rows: ChartCell[][] = [];
  for (const s of series) s.x.forEach((x, i) => rows.push([s.name, x, s.y[i] ?? null]));
  return { headers: ["series", xHeader, yHeader], rows };
}

/** Heatmap as rows x columns: the first column holds the row labels. */
export function gridTable(
  corner: string,
  columns: readonly (string | number)[],
  rowLabels: readonly (string | number)[],
  z: readonly (readonly (number | null)[])[],
): ChartTable {
  return {
    headers: [corner, ...columns.map(String)],
    rows: rowLabels.map((label, r) => [label, ...columns.map((_, c) => z[r]?.[c] ?? null)]),
  };
}

/** CSV cells: blank for missing and non-finite numbers. */
export function tableToCsvRows(table: ChartTable): string[][] {
  return table.rows.map((row) =>
    row.map((cell) => (cell === null || (typeof cell === "number" && !Number.isFinite(cell)) ? "" : String(cell))),
  );
}
