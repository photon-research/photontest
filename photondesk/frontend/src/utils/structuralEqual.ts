// Order-independent structural deep equality.
//
// Why not `JSON.stringify(a) === JSON.stringify(b)`? That comparison is
// key-order sensitive: re-spreading a config (e.g. `{ ...config, strategies }`)
// or round-tripping through the source<->config pipeline can re-order object
// keys, which makes JSON.stringify report a *false* difference even though the
// two configs are semantically identical. The session's "config changed since
// last run" dirty check (SessionTab) needs the structural comparison so the
// "revert to last run" affordance only appears on a real edit (X16).
//
// Semantics: NaN equals NaN; `undefined`-valued keys are distinct from absent
// keys; arrays are compared positionally and are never equal to plain objects.

export function structuralEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;

  // NaN === NaN is false; treat them as equal for dirty-check purposes.
  if (typeof a === "number" && typeof b === "number") {
    return Number.isNaN(a) && Number.isNaN(b);
  }

  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
    return false;
  }

  const aIsArray = Array.isArray(a);
  const bIsArray = Array.isArray(b);
  if (aIsArray !== bIsArray) return false;

  if (aIsArray && bIsArray) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!structuralEqual(a[i], b[i])) return false;
    }
    return true;
  }

  const ao = a as Record<string, unknown>;
  const bo = b as Record<string, unknown>;
  const aKeys = Object.keys(ao);
  const bKeys = Object.keys(bo);
  if (aKeys.length !== bKeys.length) return false;
  for (const key of aKeys) {
    if (!Object.prototype.hasOwnProperty.call(bo, key)) return false;
    if (!structuralEqual(ao[key], bo[key])) return false;
  }
  return true;
}
