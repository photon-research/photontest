# Data Validation And Symbol Skip Policy

Date: 2026-06-13
Status: current reference
Authority: audited validation-mode, symbol-skip, and convenience-loader failure-reporting contract for the current Photon entrypoints

## Purpose

This document records the current data-validation and symbol-skip contract in one place.

Use it when you need to know:

1. which entrypoints default to `strict`, `warn`, or `off`
2. how skipped symbols are surfaced
3. whether convenience loaders fail closed, warn, or synthesize fallback data

This is a policy reference, not a product-support claim.

## Core Rules

1. Shared-cache validation and symbol-skip behavior are explicit runtime contracts, not implementation accidents.
2. Native/live backtest entrypoints default to `strict` OHLC validation (fail-closed); exploratory/research loaders may opt into `warn` via `data_validation_mode="warn"`. Symbol-skip stays `warn` by default; canonical recon and live-quality paths additionally tighten symbol-skip where partial data would invalidate the result.
3. A path that tolerates partial fetch or symbol loss must surface that fact structurally to the caller, not only in logs.
4. Synthetic fallback is convenience-only and must not be treated as a hidden substitute for canonical data-integrity checks.

## Audited Entrypoint Table

| Entrypoint | Validation mode | Symbol skip mode | Notes |
|---|---|---|---|
| `photontest.engine.run_backtest` (`engine="photon"`) | `strict` by default | `warn` by default | Native/live default fails closed on invalid OHLC; pass `data_validation_mode="warn"` for exploratory/research loaders |
| `photontest.engine_v2.run_backtest_v2` | `strict` by default | `warn` by default | Matches native/live fail-closed validation default |
| `pt.run_backtest` | `strict` by default | `warn` by default | Shared-cache build now fails closed on invalid OHLC; `warn` is opt-in |
| `photontest.run_backtest_protocol` (`engine.python_portfolio`) | `strict` by default | `warn` by default | Python strategies follow the same fail-closed validation default |
| canonical Photon reconciliation builders (private tooling) | `strict` | `strict` with `max_skipped_symbols=0` | Canonical reconciliation runs should fail closed on validation loss or symbol skip |
| canonical reconciliation diagnostic path (private tooling) | `strict` | `strict` with `max_skipped_symbols=0` | Diagnostic artifacts should not silently absorb source loss on the canonical path |
| canonical reconciliation signal-compare path (private tooling) | inherits recon canonical build options | inherits recon canonical build options | Compile failure surfacing is now structured and honors `strict_exceptions` |
| PhotonLive Pro market-data quality gate | fail closed on `symbols_failed` or provider errors | not a skip-tolerant surface | Live deployment quality checks should reject partial truth instead of warning-only continuation |

## Shared Cache Contract

For `SharedDataCache.from_df(...)`:

1. `symbol_skip_mode="strict"` raises when one symbol cannot be materialized
2. `symbol_skip_mode="warn"` keeps the requested symbol in the cache shape, fills its matrices with `NaN`, and records `build_metadata["skipped_symbols"]` plus `build_metadata["skipped_symbol_count"]`
3. `max_skipped_symbols=0` turns even warn-mode skip into a hard failure

This means caller-visible shape stability and caller-visible skip metadata are both part of the contract.

## Engine-Boundary Contract (2026-06-13)

Two behaviors were tightened at the Photon engine entry (`coerce_to_cache`):

1. **Strict validation failures fail closed.** A `ValueError`/`MemoryError` raised by
   `SharedDataCache.from_df(...)` (validation or memory guard) now propagates instead of
   being silently routed through unvalidated fallback constructors. Only `TypeError`
   (legacy `from_df` signature incompatibility) still falls back, with a build warning.
2. **Pre-built caches are boundary-validated.** A `SharedDataCache` passed directly to the
   engine (loaded from disk, hand-built, or matrix-injected) gets a matrix-level OHLC
   sanity check (H>=L, L<=O/C<=H, positive prices, non-negative volume; all-NaN
   warmup/out-of-universe cells are tolerated). The check honors `data_validation_mode`
   (`strict` default → raise; `warn` opt-in → build warning + `UserWarning`; `off` → skip).

## Convenience Loader Contract

### `load_crypto_csv(...)`

It validates as the run does: a CSV with lower-case columns follows `data_validation_mode` (`validation_mode=` in Python).

### `load_yfinance(...)`

1. `allow_synthetic=False` fails closed when Yahoo fetch fails or returns no data
2. `allow_synthetic=True` warns and falls back to a deterministic synthetic series
3. incomplete trailing OHLC rows are dropped before validation so downstream engines do not inherit a partial live bar accidentally; a finished US day whose close Yahoo's list lacks comes from an earlier download or, for the newest session, from Yahoo's quote first (`fill_yahoo_closes`). The run's notes say so, and name the days that stay out

### `load_yfinance_multiple(...)`

1. partial symbol failure emits a `UserWarning`
2. total failure raises and names the failed symbols explicitly
3. returned DataFrames carry:
   - `attrs["symbols_requested"]`
   - `attrs["symbols_fetched"]`
   - `attrs["symbols_failed"]`

This loader is still a convenience surface, but partial failure is no longer log-only.

### `DataSource: Yahoo`, `yahoo:` and `yfinance:` data sources

These runs use saved Yahoo downloads (`photontest.data.load_saved_yahoo`). A symbol Yahoo does not have stops the
run and is named: a partial list would change rankings and trades.

### `photontest data check`

It reads prices without validation and names every bar a strict run refuses, next to doubtful prices that no validation can
refuse. It never stops or changes a run. See [Check the prices first](../data/DATA_SOURCES.md#check-the-prices-first).

## Recon And Diagnostic Contract

1. canonical recon builders use strict validation and strict symbol-skip defaults
2. `PT_PHOTON_STRICT_EXCEPTIONS=1` enables narrow strict exception surfacing for canonical Photon build or compile warning paths in recon/debug flows
3. the reconciliation signal-compare path now preserves structured `signal_compile/<engine>` failures per strategy in non-strict mode and raises immediately in strict mode

## Live Data-Quality Contract

1. live market-data fetchers must surface `symbols_failed` explicitly
2. the live data-quality gate treats provider errors and failed symbols as fail-closed conditions for canonical deployment execution
3. partial data truth must become a visible block reason, not a warning-only continuation

## Evidence Anchors

Current behavior is locked by:

1. `tests/test_engine_data_validation_policy.py`
2. `tests/test_shared_cache_symbol_skip_reporting.py`
3. `tests/test_data_yfinance_synthetic_policy.py`
4. `tests/test_engine_boundary_ohlc_validation.py` (engine-boundary OHLC checks and fail-closed strict coercion)

If one of those tests changes the contract materially, update this document in the same change.