# Instrument Metadata And Order Normalization

PhotonTest separates venue facts from order policy.

`InstrumentMetadata` is an immutable snapshot of factual price and quantity
increments, minima, point value, currencies, revision, effective time, expiry,
and per-field provenance. Unknown is represented by `None`; it is not the same
as an explicit no-minimum fact. Values must be finite and positive when known.

`OrderNormalizationPolicy` selects contextual rounding. The default
conservative policy rounds quantity down, buy limits down, sell limits up, buy
stops up, and sell stops down. Limit-on-close orders use the same directional
policy as ordinary limit orders. Decimal lattice arithmetic makes ties,
sub-dollar steps, and repeated normalization deterministic.

`normalize_order` is pure. Its result records requested and normalized fields,
per-field action, reason codes, metadata and policy identity, and a canonical
evidence hash. It checks minima after rounding and revalidates stop-limit
relationships. Minimum notional uses the normalized limit, then normalized
stop, then an explicit reference price; a market order with a notional minimum
and no reference price is rejected.

The live stub preview now uses this core contract. Alpaca, IBKR, and CCXT
submission paths remain unchanged until broker-open certification. Their
previews can be mapped read-only with `instrument_metadata_from_preview`;
callers must label every fact as `broker_fact` or
`assumed_policy_default`. This prevents an asset-class fallback from being
misrepresented as a broker-returned constraint.

Backtests remain unchanged when metadata is absent. Existing explicit
`PriceRound`, `QtyRound`, and compatibility settings retain precedence; the
core contract does not infer a tick from displayed decimal places.

Native RealTest evidence remains versioned and bounded. The accepted 2.0.32
packet covers omitted, zero, and scalar daily `PriceRound`/`QtyRound` cases.
The expanded limit-trigger and same-kind child-order probes currently cannot be
run because the local RealTest license has expired, so those cases are
`needs_evidence`, not rejected semantics or supported parity.
