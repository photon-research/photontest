# Run Input Manifest

Status: current public contract
Schema: `photontest.run-input-manifest.v2`

Every supported public backtest entry point returns a content-bound input manifest.
GUI and worker results persist the same contract in `ResultModel.input_manifest` and
in the completed-run receipt's data section.

The manifest binds:

- exact normalized data content and provider-query digests;
- provider/version, realized symbols and coverage, columns, and row/cell count;
- requested start/end, engine, timezone, calendar, session, timeframe, and bar label;
- adjustment, missing-data, snapshot, ranking, date-slice, warmup, and continuous-
  futures policies.

Every v2 manifest also carries a sealed `data_contract` projection. It keeps the
facts needed to interpret the run together: symbol-lifecycle policy; timezone,
calendar, session, and frequency; price basis; dividend and split policy;
instrument point value, tick, currency, and contract identity when bound;
source/settings identity; span and coverage; realtime status; selection method;
and membership state.

Membership is `known`, `unknown`, or `not_applicable`. An unknown membership
state leaves the backtest usable for diagnostics but sets
`strategy_quality_eligible=false` and emits `membership_unknown`; reports and
promotion workflows must not turn that run into a strategy-quality claim.

`manifest_sha256` covers the full v2 payload except its self-reference and mutable
`manifest_id`; unlike the reconciliation v1 hash, it includes the engine. Loading a
stored manifest verifies the hash and fails if the payload was changed.

Provider query values are hashed before redaction. Keys that can contain passwords,
tokens, authorization headers, API keys, client secrets, or private keys are stored as
`[redacted]`; secret changes still produce a different `query_sha256`.

Direct in-memory calls use `in_memory`, `in_memory_dataframe`, or
`in_memory_arrays` as the provider and hash the matrices/arrays actually passed to the
engine. When source dates, calendar, adjustment, or bar-label semantics are not
available to a legacy/reference API, the manifest says `unspecified`; it never invents
those facts.

The older `photontest.reconciliation.input-manifest.v1` remains readable for immutable
RealTest comparison evidence. Its hash intentionally excludes engine identity so two
engines can be compared over the same declared input. New ordinary runs use v2.

Declared portfolio snapshots and feature-table inputs fail closed when missing or
invalid. PhotonTest does not replace them with a demo strategy or silently omit an
enrichment source.

## Corporate-action activation

A column named `DIV`, `Dividends`, or similar remains available as strategy data,
but its name alone never authorizes a cashflow. Dividend and canonical
`split_ratio` processing require the explicit `corporate_action_policy` contract
(`separate_actions`, `separate_cash_actions`, or
`raw_with_separate_actions`). A resolved `feature_tables.corporate_actions`
input supplies that contract automatically. An action is refused when the price
basis already embeds that same action: for example, a second split on
split-adjusted prices or dividend cash on total-return-adjusted prices.
Split-adjusted prices may still receive explicitly sourced cash dividends.

## Semantic provenance emission

Managed run manifests currently emit only these truthful states: `loader_fact`,
`explicit_configuration`, and `unavailable`. `provider_assertion` and
`frame_metadata` remain reserved states because the current loader contract does not
provide the evidence needed to emit them. Presentation surfaces must show the three
emitted states and must not describe the contract as emitting five states.
