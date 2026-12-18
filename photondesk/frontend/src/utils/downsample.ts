/**
 * Equity/series downsampling for Plotly.
 *
 * Long equity/drawdown traces (one point per bar over years) bloat the Plotly
 * payload and slow rendering with no visible benefit on a few-hundred-pixel-wide
 * chart. This module caps any single trace to a bounded number of points BEFORE
 * it reaches Plotly, while preserving the visual shape.
 *
 * `lttb` (Largest-Triangle-Three-Buckets) is the default: it splits the series
 * into N buckets and keeps, per bucket, the point forming the largest triangle
 * with its neighbours — which preserves peaks/troughs (extrema) far better than a
 * naive stride. The first and last points are always retained.
 */

/** Default cap on points per trace before downsampling kicks in. */
export const DEFAULT_DOWNSAMPLE_CAP = 5000;

/**
 * Largest-Triangle-Three-Buckets downsampling over a numeric y-series.
 *
 * Returns the indices of the points to keep (length <= `threshold`), always
 * including the first and last index. Returns all indices unchanged when the
 * series already fits within `threshold` (or `threshold` is too small to bucket).
 */
export function lttbIndices(yValues: number[], threshold: number): number[] {
  const n = yValues.length;
  if (threshold >= n || threshold < 3) {
    return Array.from({ length: n }, (_, i) => i);
  }

  const sampled: number[] = [];
  // Bucket size for the middle region (first + last points are fixed).
  const bucketSize = (n - 2) / (threshold - 2);

  let a = 0; // index of the previously selected point (anchor)
  sampled.push(0); // always keep the first point

  for (let i = 0; i < threshold - 2; i++) {
    // Range for the NEXT bucket (used to compute its average point).
    let avgRangeStart = Math.floor((i + 1) * bucketSize) + 1;
    let avgRangeEnd = Math.floor((i + 2) * bucketSize) + 1;
    avgRangeEnd = avgRangeEnd < n ? avgRangeEnd : n;

    let avgX = 0;
    let avgY = 0;
    const avgRangeLength = avgRangeEnd - avgRangeStart;
    for (; avgRangeStart < avgRangeEnd; avgRangeStart++) {
      avgX += avgRangeStart; // x is the index (uniform spacing)
      avgY += yValues[avgRangeStart];
    }
    avgX /= avgRangeLength;
    avgY /= avgRangeLength;

    // Range for the CURRENT bucket (the one we pick a point from).
    const rangeOffs = Math.floor(i * bucketSize) + 1;
    const rangeTo = Math.floor((i + 1) * bucketSize) + 1;

    const pointAX = a;
    const pointAY = yValues[a];

    let maxArea = -1;
    let maxAreaIndex = rangeOffs;
    for (let j = rangeOffs; j < rangeTo; j++) {
      // Triangle area between anchor A, candidate j, and next-bucket average.
      const area =
        Math.abs(
          (pointAX - avgX) * (yValues[j] - pointAY) -
            (pointAX - j) * (avgY - pointAY),
        ) * 0.5;
      if (area > maxArea) {
        maxArea = area;
        maxAreaIndex = j;
      }
    }

    sampled.push(maxAreaIndex);
    a = maxAreaIndex; // this point becomes the next anchor
  }

  sampled.push(n - 1); // always keep the last point
  return sampled;
}

/**
 * Downsample a y-series to at most `threshold` points using LTTB.
 * Passes through unchanged when already within the cap.
 */
export function downsampleSeries(
  yValues: number[],
  threshold: number = DEFAULT_DOWNSAMPLE_CAP,
): number[] {
  if (yValues.length <= threshold) return yValues;
  const idx = lttbIndices(yValues, threshold);
  return idx.map((i) => yValues[i]);
}

/**
 * Downsample a paired (x, y) trace to at most `threshold` points using LTTB on
 * the y-values, keeping the matching x-values. `x` may be dates (strings) or
 * numbers. Both arrays must be the same length. Passes through unchanged when
 * already within the cap. Preserves first + last points. Missing values (null)
 * are never read as 0: each stretch between them is sampled on its own, and one
 * null is kept per gap so the line breaks there.
 */
export function downsampleXY<X, Y extends number | null>(
  x: X[],
  y: Y[],
  threshold: number = DEFAULT_DOWNSAMPLE_CAP,
): { x: X[]; y: Y[] } {
  const n = Math.min(x.length, y.length);
  if (n <= threshold) return { x, y };
  const idx: number[] = [];
  for (let start = 0, end = 0; start < n; start = end) {
    const gap = y[start] === null;
    while (end < n && (y[end] === null) === gap) end += 1;
    if (gap) {
      idx.push(start);
      continue;
    }
    const share = Math.max(3, Math.floor((threshold * (end - start)) / n));
    for (const i of lttbIndices(y.slice(start, end) as number[], share)) idx.push(start + i);
  }
  return {
    x: idx.map((i) => x[i]),
    y: idx.map((i) => y[i]),
  };
}
