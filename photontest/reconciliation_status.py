"""Status policy for RealTest reconciliation packets.

Input contract:
- mismatches are mapping-like rows with a ``bucket`` value.
- bucket names must already be validated against the public reconciliation
  bucket vocabulary before release claims are trusted.

Output contract:
- no mismatches -> ``matched``.
- any blocking mismatch -> ``blocked``.
- only not-comparable-evidence rows -> ``not_comparable`` (promotion stays blocked; the
  artifacts proved nothing rather than disagreed — two empty exports that agree must not be
  called either matched or mismatched).
- all other mismatches -> ``mismatched``.

Ordering/configuration:
- bucket counts are returned in sorted known-bucket order for stable packets.
- unknown or missing bucket values raise ``KeyError`` so new buckets cannot
  silently bypass release-status review.

Performance:
- linear in mismatch count, with no artifact or DataFrame reads.
"""

from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

from photontest.realtest_artifacts import MISMATCH_BUCKETS


BLOCKING_MISMATCH_BUCKETS = frozenset(
    {
        "photontest_execution_not_run",
        "realtest_export_missing",
        "unsupported_or_recipe_required",
    }
)

#: Rows that say the evidence could not establish equivalence at all — empty exports, for
#: example. Distinct from a numeric or semantic disagreement: a run whose only findings are
#: in these buckets gets ``not_comparable``, never ``mismatched``.
NOT_COMPARABLE_BUCKETS = frozenset({"not_comparable_evidence"})


def status_from_mismatches(mismatches: Sequence[Mapping[str, Any]]) -> str:
    """Return the public reconciliation packet status for mismatch rows."""
    if not mismatches:
        return "matched"
    buckets = {mismatch.get("bucket") for mismatch in mismatches}
    if buckets & BLOCKING_MISMATCH_BUCKETS:
        return "blocked"
    if buckets <= NOT_COMPARABLE_BUCKETS:
        return "not_comparable"
    return "mismatched"


def mismatch_bucket_counts(
    mismatches: Sequence[Mapping[str, Any]],
    *,
    known_buckets: Collection[str] | None = None,
) -> dict[str, int]:
    """Count mismatch buckets using the stable public bucket vocabulary."""
    buckets = MISMATCH_BUCKETS if known_buckets is None else known_buckets
    counts = {bucket: 0 for bucket in sorted(buckets)}
    for mismatch in mismatches:
        counts[str(mismatch["bucket"])] += 1
    return counts
