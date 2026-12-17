# Point-in-time equities input contract

This contract makes a bring-your-own equities dataset structurally auditable in
PhotonTest. It does **not** certify that a vendor's history is true,
survivorship-free, or free of retrospective corrections.

## Required files

Supply a CSV or parquet dataset and a versioned JSON sidecar. By default the
validator looks for `<dataset-stem>.pit.json`; another path may be supplied
explicitly.

The dataset must contain:

- `date` and `symbol`, either as columns or named MultiIndex levels;
- numeric `O`, `H`, `L`, `C`, and `V` columns;
- a non-null boolean membership column, normally `is_in_universe`;
- unique `(date, symbol)` keys;
- monotonically increasing dates within every symbol.

Missing rows mean **unknown**, not `is_in_universe=False`. Membership must be
stated on rows where it is known. PhotonTest does not fill absent membership or
silently inject a universe filter.

The sidecar schema version 1 requires:

| Field | Meaning |
|---|---|
| `schema_version` | Must be `1`. |
| `dataset_sha256` | SHA-256 of the exact CSV/parquet bytes. |
| `data_source_id` | Stable, non-secret source/revision identity. |
| `price_source`, `price_revision` | Price provenance. |
| `membership_source`, `membership_revision` | Membership provenance. |
| `adjustment_policy` | `adjusted_no_separate_actions` or `unadjusted_with_separate_actions`. |
| `applies_separate_corporate_actions` | Must agree with `adjustment_policy`. |
| `calendar`, `timezone` | Dataset trading-calendar interpretation. |
| `membership_announcement_convention` | What, if anything, is known at announcement time. |
| `membership_effective_date_convention` | When membership becomes visible to a strategy. |
| `as_of`, `built_at` | ISO-8601 provenance times. |
| `delisted_history` | Explicit coverage declaration; `unknown` produces a warning. |
| `missing_row_semantics` | Must be `unknown_not_false`. |
| `membership_column` | Dataset membership column name. |
| `membership_policy` | Must be `explicit_entry_gate`. |

Sidecars must not contain credentials, API keys, access tokens, passwords, or
credential-bearing URLs.

## Validation and labels

Run:

```powershell
python -m scripts.validate_pit_equities_dataset data/history.parquet --identity
```

- `PASS`: the structural and provenance-binding contract passes.
- `WARN`: structure passes but a declared claim, such as delisted coverage, is
  incomplete or unverifiable.
- `FAIL`: the dataset cannot carry validated PIT identity. Examples include a
  stale hash, duplicate keys, invalid dates/membership, missing OHLCV or
  provenance, ambiguous adjustment handling, and potential double application
  of corporate actions.

`PASS` and `WARN` do not mean “survivorship-free.” They mean that later runs can
identify exactly which declared input was used.

At run creation PhotonTest rechecks the dataset hash. A changed or unavailable
file downgrades only the validated claim to `provenance_only`; ordinary research
still runs. The compact identity is included in the run fingerprint and run
artifact, then copied through reruns and sweeps without rehashing on every trial.

## Strategy membership gate

The `validated_pit_membership` run label is stricter than a valid file:

- every entry-capable DSL strategy must reference the declared membership
  column in `EntrySetup` or its selector universe;
- a referenced library expression may supply the gate;
- an already-held position is not automatically liquidated when membership
  becomes false; the strategy's exits and explicit data policy remain in
  control;
- Python callbacks are not statically certified and receive
  `manual_membership_review`;
- missing gates downgrade the run to `provenance_only` with a visible warning.

The effective-date convention is causal: membership first visible on session
`T` cannot create a signal on `T-1`. Normal Photon execution timing still
determines when a valid signal fills.

## Deterministic data-quality findings

The validator fails structural defects: non-finite OHLCV, non-positive prices,
negative volume, OHLC inconsistency, duplicate keys, and non-monotonic symbol dates. It
also reports union-date coverage gaps by symbol without guessing that a missing row
means non-membership. Heuristic findings are warnings, not economic-truth validation:
adjacent close ratios at or beyond `1.8x`/`1/1.8x`, absolute adjacent close returns of
`50%` or more, and volume above `50x` the dataset median. Thresholds and counts are
embedded in `quality_summary` so reports are deterministic and auditable.

Run the maintained redistributable recipe with:

```powershell
.\.venv\Scripts\python.exe examples\pit_equities_membership_example.py `
  --output-dir C:\tmp\photontest_pit_example
```

The example validates its dataset and sidecar, uses `is_in_universe` in the entry gate,
persists the compact data identity in the run specification, and reopens it exactly. It
is structurally auditable synthetic evidence, not vendor certification.

## Recipe 1: PhotonData to an offline PIT file

When PhotonData is installed in the same environment, request membership as a
column rather than filtering rows away. The exact provider call depends on the
installed PhotonData revision; the required intent is equivalent to:

```python
frame = fd.get(
    universe="sp500",
    membership="column",
    start="2010-01-01",
    end="2025-12-31",
)
frame.to_parquet("sp500_pit.parquet")
```

Create `sp500_pit.pit.json` from the provider's actual price, membership,
revision, adjustment, delisting, calendar, and timing metadata. Validate once,
then use the exported parquet offline. Do not describe a current constituent
list applied backward through time as PIT membership.

## Recipe 2: CSV/parquet from another provider

Normalize provider columns to the required date/symbol/OHLCV shape, retain the
historical boolean membership column, export deterministically, calculate the
file SHA-256, and write the sidecar from the provider's provenance. Then run the
validator and attach its `data_identity` to `PortfolioConfig.data_provenance`.

Arbitrary CSV/parquet remains `provenance unknown` until this validation is
performed. `yfinance:` is a convenient current-symbol workflow, not historical
PIT fundamentals or membership. `demo_etf` is offline demonstration data and is
not research evidence.
