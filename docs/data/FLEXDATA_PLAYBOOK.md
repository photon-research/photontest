# PhotonData playbook

## Installation and capability truth

This guide assumes a compatible PhotonData package is already installed. It is
an optional integration. The PhotonTest installer does not include it. For CSV,
Yahoo Finance, and the offline demo, see [data sources](DATA_SOURCES.md).
`probe_flexdata_capability()` reports only portable
mode/version/capability facts; it does not put a local absolute path in run
identity.

Core-only installs remain valid. Calling `load_flexdata` without the capability
raises an actionable `FlexDataCapabilityError`. For deterministic reads use
`sync=False, realtime=False`.

`probe_flexdata_capability()` distinguishes `not_installed`, `import_failed`,
`incompatible_surface`, and `ready`. A provider is compatible only when its public
`get()` surface supports explicit `sync` and `realtime` controls; futures contract
identity is a separate capability. PhotonTest does not treat an unrelated or malformed
module named `photondata` as usable merely because import discovery found it.

## What PhotonData is

- Local-first OHLCV store (Parquet per symbol) with a small API surface (`import photondata as fd`).
- Designed for reuse: download once, run many backtests without re-fetching.
- Supports equities (Polygon/EODHD), futures (Databento), and crypto (Binance Vision + optional CCXT tail).

## Core behaviors to remember

- **Auto-sync default**: `fd.get(..., sync=True)` is the default and may download missing data.
  - For reproducible/offline runs: set `sync=False`.
  - For forced refresh: `sync="force"`.
- **Realtime**:
  - `realtime=True` appends “today” partial candles (equities/crypto) when supported.
  - For reproducibility, keep `realtime=False` in backtests unless you explicitly want partial bars.
- **Ticker/entity safety**: by default `fd.get("V")` returns the current entity’s history (prevents ticker reuse contamination).

## Quick recipes (copy/paste)

### Equities: download + read

```python
import photondata as fd

# Download daily (stores raw+adjusted where supported)
fd.download(["AAPL", "MSFT", "SPY"], start="2015-01-01", timeframe="1d")

# Read stacked multi-symbol bars (index: time,symbol; lowercase columns)
bars = fd.get(["AAPL", "MSFT"], start="2020-01-01", sync=False, realtime=False)
```

### Crypto: download + read

```python
import photondata as fd

fd.download_crypto(["BTCUSDT", "ETHUSDT"], start="2020-01-01", timeframe="1d")  # perps by default
btc = fd.get("BTCUSDT", market="crypto", sync=False, realtime=False)

# Spot (optional)
fd.download_crypto(["BTCUSDT"], start="2020-01-01", market_type="spot")
btc_spot = fd.get("BTCUSDT", market="crypto-spot", sync=False, realtime=False)
```

### Futures: robust backfill + read

```python
import photondata as fd

# Full historical backfill + build derived artifacts (daily, rolls, adjusted)
fd.download_futures(["ES", "NQ"], start="2015-01-01", chunk_days=90, max_workers=2, retries=5, resume=True, build=True)

es_1d = fd.get("ES", market="futures", timeframe="1d", sync=False, realtime=False)
es_1m_rth_raw = fd.get("ES", market="futures", timeframe="1m", session="rth", adjusted=False, sync=False, realtime=False)
```

For futures research requiring dated-contract identity, request the observed contract explicitly:

```python
import photondata as fd

es_with_contract = fd.get(
  "ES",
  market="futures",
  timeframe="1d",
  include_contract=True,
  sync=False,
  realtime=False,
)
```

This loader capability does not imply scheduled-live futures support. The current scheduled product supports Alpaca equities and Binance USD-M perpetuals; consult the live capability matrix for execution support.

## Using PhotonData in PhotonTest

### Via MCP / GUI (recommended default)

- `data_source="flexdata:AAPL,MSFT,QQQ"`

or

- `data_source="flexdata"` with:
  - `engine_options={"symbols_include": ["AAPL", "MSFT"]}`
  - or `engine_options={"flexdata_universe": "sp500"}` (PIT index universe; supports `membership="column"|"filter"|None` via `flexdata_kwargs`)
  - or `engine_options={"flexdata_universe_kwargs": {"top": 500, ...}}`
  - and optionally `engine_options={"flexdata_kwargs": {"sync": False}}` for offline/deterministic behavior.

See [`DATA_SOURCES.md`](DATA_SOURCES.md) for all supported keys (`flexdata_market`, `flexdata_timeframe`, `flexdata_realtime`, etc.).

### Native/Python (reproducible code artifact)

PhotonTest provides `load_flexdata()` which normalizes to backtest columns `O/H/L/C/V`:

```python
from photontest.data import load_flexdata

df = load_flexdata(["AAPL", "MSFT"], start="2015-01-01", end="2025-12-31", realtime=False, sync=False)
```

## Inspect / manage local store

```python
import photondata as fd

fd.info()
fd.info(market="futures")
fd.info(market="crypto")

fd.symbols(market="futures")
fd.crypto_symbols()  # perps
```

## Live trading safety note

PhotonTest live uses `FlexDataProvider` which forces `sync=False` so it never blocks on network downloads. Keep PhotonData downloads or updates in a separate scheduled job.

Futures binding, entry-rebind, and roll-analysis code remains available for
research and historical artifact interpretation. It is not a scheduled IBKR
futures execution path. No checked-in config or operator command enables dated
futures, and scheduled activation rejects that product before mutation.

## Common gotchas

- **First run latency**: if `sync=True`, the first `fd.get()` may download; subsequent runs are fast.
- **Timezone**: crypto timestamps mark the candle open in UTC. See the PhotonData docs for equity and futures session conventions.
- **Partial today bar**: `realtime=True` can change results; keep it off for backtests unless you’re intentionally doing “as-of-now” research.


### Photon continuous futures identity

`pt.load_flexdata(['ES.n.0'], market='futures', timeframe='1h', session='full',
include_contract=True, adjusted=False, sync=False, realtime=False)` requests
PhotonData's ES root and returns the canonical ES.N.0 logical identity. Root-only
requests retain their existing identity; asking for both yields both spellings
with the same bars and a single underlying root request. Individual contract
symbols are not rewritten. Returned contracts and timezone remain source
observations; the loader does not synthesize expiry or rolls. Nonpositive
adjusted prices remain unsupported by execution validation.

Use `examples/research_futures_economics.py --help` for an offline, single-book
recipe with explicit supplied economics and dates. Different PointValues in one
imported portfolio require the later engine slice and currently refuse.
