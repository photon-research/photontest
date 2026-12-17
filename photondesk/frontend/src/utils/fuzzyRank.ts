/**
 * Lightweight fuzzy ranking for the command palette.
 *
 * Pure, dependency-free subsequence matcher with scoring boosts for
 * contiguous runs, prefix matches, and word-boundary hits. Returns the
 * items that subsequence-match the query, sorted best-first. An empty
 * query returns every item in its original order (so callers can layer
 * recents/ordering on top).
 */

export interface FuzzyRankResult<T> {
  item: T;
  score: number;
}

const WORD_BOUNDARY = /[\s/_:.\-]/;

/**
 * Score a single candidate string against a (lowercased) query.
 * Returns null when the query is not a subsequence of the candidate.
 */
function scoreMatch(query: string, candidate: string): number | null {
  if (query.length === 0) return 0;

  const lowerCandidate = candidate.toLowerCase();
  let score = 0;
  let queryIndex = 0;
  let prevMatchIndex = -2; // so the first match is never "contiguous"

  for (let i = 0; i < lowerCandidate.length && queryIndex < query.length; i++) {
    if (lowerCandidate[i] !== query[queryIndex]) {
      continue;
    }

    // Base point for a matched character.
    score += 1;

    // Contiguous run with the previous matched character.
    if (i === prevMatchIndex + 1) {
      score += 5;
    }

    // Prefix match (start of the string).
    if (i === 0) {
      score += 10;
    } else if (WORD_BOUNDARY.test(lowerCandidate[i - 1])) {
      // Word-boundary match (first char after a separator).
      score += 8;
    }

    prevMatchIndex = i;
    queryIndex += 1;
  }

  if (queryIndex < query.length) {
    return null; // not all query characters matched
  }

  // Prefer shorter candidates when scores would otherwise tie.
  score -= candidate.length * 0.01;

  return score;
}

/**
 * Rank `items` against `query`. `keyFn` may return one or more strings to
 * match against (e.g. label + keywords); the best-scoring key wins.
 *
 * Empty/whitespace query → all items in original order, score 0.
 */
export function fuzzyRank<T>(
  query: string,
  items: T[],
  keyFn: (item: T) => string | string[],
): FuzzyRankResult<T>[] {
  const trimmed = query.trim().toLowerCase();

  if (trimmed.length === 0) {
    return items.map((item) => ({ item, score: 0 }));
  }

  const results: Array<FuzzyRankResult<T> & { order: number }> = [];

  items.forEach((item, order) => {
    const rawKeys = keyFn(item);
    const keys = Array.isArray(rawKeys) ? rawKeys : [rawKeys];

    let best: number | null = null;
    keys.forEach((key, keyIndex) => {
      const matchScore = scoreMatch(trimmed, key);
      if (matchScore === null) return;
      // The primary key (label) is worth slightly more than fallback
      // keywords so a label match outranks a keyword-only match.
      const weighted = keyIndex === 0 ? matchScore : matchScore - 2;
      if (best === null || weighted > best) {
        best = weighted;
      }
    });

    if (best !== null) {
      results.push({ item, score: best, order });
    }
  });

  results.sort((a, b) => (b.score - a.score) || (a.order - b.order));

  return results.map(({ item, score }) => ({ item, score }));
}
