# Reconciliation Evidence Contract

PhotonTest reconciliation is evidence-derived. A caller may describe a residual as
accepted or recipe-required, but cannot make unequal, missing, empty, or non-finite
evidence `matched` by supplying a status string.

The compact R0-R6 packet uses this oracle hierarchy:

1. `native_realtest` — identified native/private executable and source evidence;
2. `public_native_fixture` — immutable native-produced public fixtures;
3. `frozen_reference` — immutable non-native reference evidence;
4. `self_comparison` — diagnostic evidence only.

The general packet builder cannot attest an oracle and is capped at
`diagnostic_only`, even when every compared level matches and native-shaped
identities are supplied. The first two classes can support `exact` only in the
separate owner-verified artifact workflow, which remains an external gate. Missing
or empty evidence is `unavailable` and blocks promotion.

## Comparison rules

- Both sides and all R0-R6 levels must be present and non-empty for exact promotion.
- Status is recomputed from the left/right values using the declared per-field or
  absolute tolerances.
- R3-R5 causal and money-path differences block even when their aggregate PnL nets
  to zero; caller-classified accepted residuals cannot override that gate.
- Exact-capable evidence requires explicit RealTest executable/source, Photon
  version/source, and data-content identities. PhotonDesk's shaping endpoint is
  always `self_comparison`; it cannot attest native evidence.
- Accepted differences require classified residuals. Unknown classifications fail
  preflight.
- `packet_sha256` covers the complete packet except the hash field itself;
  `verify_reconciliation_packet` rejects edits or stale copied content.
- RealTest CSV reconciliation treats empty exports and incomplete trade-key overlap
  as mismatches. Aggregate equality is not semantic alignment.

Native/private RealTest runs remain an external owner gate. Local replay, frozen
fixtures, and self-comparison must never be described as fresh native parity.
