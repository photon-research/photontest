# Category capacity

Date: 2026-08-07
Status: Photon-native research/backtest contract with one bounded native fixture verified

Photon supports one bounded category-cap path. A strategy may declare a pure `category`
expression and an optional static non-negative `max_same_cat`. StatsGroups may declare
`max_same_category` for the union of their member strategies.

## Contract

- Category is evaluated only for eligible setups through the normal expression-preparation and
  compiler path. Eligible values must be finite and integer-like within `1e-9`.
- Category `0` is uncategorized and consumes no category capacity. Negative integers are normal
  categories.
- Omitted `max_same_cat` is unlimited. Explicit `0` rejects every setup whose category is nonzero.
- Capacity counts open occupants, pending occupants, and candidates selected earlier in the same
  allocation pass. Rejected candidates do not consume capacity, so lower-ranked viable candidates
  may still be selected.
- The category freezes when the entry is reserved. Later market-data changes cannot move a pending
  order or open position between categories. Cancellation and full exit release the frozen value;
  partial exits retain it.
- The default-off path allocates no category matrix and no category lifecycle state.

## Refusals and compatibility

RTS `Category` and static non-negative integer `MaxSameCat` import into this Photon-native path.
Native RealTest 2.0.32.0 matches the exact minimized `Category: 1`, `MaxSameCat: 2`, three tied
`NextOpen` setup fixture in `docs/oracles/p10_category_caps_2026-08-07/`: AAA and BBB are selected,
CCC is skipped with native reason `max same category`, both entries fill at the next open, and the
native transaction log proves earlier same-pass selections consume capacity.

That observation does not promote the broader Photon contract to native parity. Category zero and
negative values, omitted and explicit-zero caps, formula coercion/tolerance, frozen lifecycle,
StatsGroup scope, cancellation/release, legacy options, and category/pyramiding interactions were
not tested by the native packet and retain their Photon-native or refused status.

The compiler rejects these ambiguous combinations before execution:

- strategy/StatsGroup category caps with legacy runtime `max_same_cat` or `symbol_categories`;
- category caps with pyramiding;
- `max_same_cat` without a category expression;
- runtime-dependent, non-finite, or non-integer eligible category values.

Legacy global category options remain unchanged when the new strategy/StatsGroup fields are absent.
Live use remains rejected.
