# PhotonTest data sources

Start with your own CSV files, the Yahoo Finance loader, or the built-in
synthetic demo. See the [source install](../../README.md#quick-start)
for the `data` extra that adds Yahoo Finance and Parquet support.

PhotonTest backtests expect OHLCV in a MultiIndex DataFrame `(date, symbol)` and use `RunSpec.data_source` to load data.

Run `photontest-example research-journey --output ./photontest-demo-results` to
check an install offline with synthetic daily and intraday data.

## Quick chooser

- **Use `yfinance:`** for quick demos or when you don’t want to prepare a local store.
- **Use CSV paths** for custom datasets or external exports.
- **Use `demo_etf`** for a built-in test dataset.
- **Use `binancevision:`** for daily crypto data in a local cache.

## Optional PhotonData integration

PhotonData is our separate, free (MIT) local data store:
[github.com/photon-research/photondata](https://github.com/photon-research/photondata).
Install it with `pip install photondata`. The settings below apply once it is installed.
PhotonTest works with the other data sources without it.

The data source prefix is still `flexdata` (for example `data_source="flexdata:AAPL"`), and so are the
`flexdata_*` option names and the `load_flexdata()` function. Only the package name changed.

### Bias-free PIT datasets (recommended default shape)

For PIT index universes (e.g. S&P 500), prefer the **one-step** flow:

- `fd.get(universe=..., membership="column")` → **union-of-symbols + `is_in_universe` flag**

This produces a bias-resistant dataset shape for research (you can always filter later), and keeps membership logic explicit in the data.

### Selector-first stocks-in-play contract

For selector-first intraday equities work, treat the universe loader shape itself as part of the experiment contract.

- `flexdata_universe`, `flexdata_universe_kwargs`, and `flexdata_kwargs.membership` change candidate visibility and ranking comparability, so changing them changes selector provenance.
- Preferred realistic-research shape: point-in-time union-of-symbols plus explicit membership flag (`membership="column"`). This keeps candidate membership auditable while preserving aligned matrices.
- Ranked universes are supported, but the ranked-universe recipe itself is part of the selector contract. `top`, ranking field, and ranking window must be considered part of the experiment identity.
- Members-only filtered data (`membership="filter"`) is supported for bounded research, but it is not the same contract as union-plus-membership and should not be presented as a PIT-equivalent realistic universe unless the limitation is explicit.
- Fixed symbol lists are fine for bounded examples, smoke tests, and compatibility baskets, but they are not a substitute for point-in-time membership when the claim is realistic stocks-in-play research.
- Survivorship-biased shortcuts should stay outside the promoted realistic-research claim unless the limitation is called out explicitly.

### MCP / GUI backtests (string `data_source`)

- **Inline symbols**:
  - `data_source="flexdata:AAPL,MSFT,QQQ"`
- **Use `engine_options.symbols_include`**:
  - `data_source="flexdata"` with `engine_options={"symbols_include": ["AAPL", "MSFT"]}`
- **PIT index universe (recommended)**:
  - `data_source="flexdata"` with `engine_options={"flexdata_universe":"sp500","flexdata_kwargs":{"membership":"column","sync":False,"realtime":False}}`
- **Top-N / ranked universe (preferred)**:
  - `data_source="flexdata"` with `engine_options={"flexdata_universe": {"kind":"ranked","top":500,"by":"volume","window":63}, "flexdata_kwargs":{"sync":False,"membership":"filter"}}`
- **Legacy dynamic universe**:
  - `data_source="flexdata"` with `engine_options={"flexdata_universe_kwargs": {"top": 500, "min_price": 5.0}}`

### PhotonData engine_options keys

These are consumed by the GUI/MCP adapter (`photontest/app_services/adapters/photontest_adapter.py`) when `data_source` starts with `flexdata`.

- **`flexdata_universe`**: `str | dict | None`
  - When provided, uses `fd.get(universe=..., ...)` (first-class universes).
  - Examples:
    - `"sp500"`: point-in-time S&P 500 membership (union + optional `is_in_universe` flag or members-only filtering via `flexdata_kwargs`).
    - `{"kind":"ranked","top":500,"by":"volume","window":63}`: dynamic top-by-volume universe (computed from the local store).
- **`flexdata_universe_kwargs`**: `dict | None`
  - When provided, uses `fd.universe(**flexdata_universe_kwargs)` instead of a static symbol list.
- **`flexdata_kwargs`**: `dict`, passthrough to PhotonData reads
  - Important: PhotonData's `fd.get(..., sync=True)` is the default. You can control this via:
    - `engine_options={"flexdata_kwargs": {"sync": True}}` (convenient, may download)
    - `engine_options={"flexdata_kwargs": {"sync": False}}` (offline/deterministic; raises if missing)
    - `engine_options={"flexdata_kwargs": {"sync": "force"}}` (force re-download)
  - Universe-specific knobs (when using `flexdata_universe`):
    - `membership`: `"column"` (default) to add `is_in_universe`, `"filter"` to return members-only, or `None` for union-only.
    - `membership_column`: name for the membership flag (default `is_in_universe`).
    - `universe_provider`: optional override for index universes (e.g. local CSV/parquet membership file).
      - Note: for PIT index membership, the membership vendor is called **`provider`** (EODHD default) and is distinct from the OHLCV **`source`** (`polygon`/`eodhd`/etc). In PhotonTest, `source` is controlled by `data_source="flexdata"` + `flexdata_kwargs` (e.g. `{"source":"polygon"}`), while PIT membership provider is controlled via `universe_provider` (file) or `provider` inside `flexdata_universe` dict specs.
- **`flexdata_timeframe`**: str, default `"1d"`
- **`flexdata_market`**: optional str (e.g. `"futures"`, `"crypto"`, `"crypto-spot"`)
- **`flexdata_realtime`**: bool, default `False`
  - Keep `False` for reproducible research; enable only when you explicitly want partial “today” candles appended.

### Recommended reproducibility stance

- **Best practice**: pre-download once, then run offline (`sync=False`) for deterministic research.
- **Live safety**: the live `FlexDataProvider` forces `sync=False` (no surprise network calls during trading).

### Futures continuous-root research binding

- PhotonData futures bars may carry the human-readable `contract` column for
  research, contract-binding analysis, accounting, and roll studies.
- PhotonTest retains entry-rebind and position-roll code as research and
  historical implementation evidence.
- IBKR dated futures are not a supported scheduled product: there is no current
  runnable config or operator command, and activation fails before mutation.

### Column-case note (research vs live)

- **Backtests**: `photontest.data.load_flexdata()` normalizes PhotonData output to `O/H/L/C/V`.
- **Live pipeline**: `FlexDataProvider` keeps PhotonData's native lowercase OHLCV and the live adapter normalizes later.

## `yfinance:` (quick, no local store)

Examples:
- `data_source="yfinance:SPY"`
- `data_source="yfinance:SPY,QQQ,AAPL"`

Requires the `data` or `yfinance` extra and internet access. Downloads are subject
to rate limits and data revisions. Keep a local copy to reproduce a run.

## `binancevision:` (crypto cache)

Examples:
- `data_source="binancevision:um"` (USDT-M perps daily)
- `data_source="binancevision:spot"` (spot daily)

To fill an empty cache, use `sync_binancevision_daily` or
`sync_binancevision_full_history`. Use `describe_binancevision_cache` to inspect it.

## CSV paths

Examples:
- `data_source="/abs/path/to/file.csv"`
- `data_source="./relative/path.csv"`

Use this for custom datasets (or exports from PhotonData/duckdb).

### CSV load cache

A single CSV file of 32 MiB or more is parsed once and the loaded bars are kept in a
binary cache, so later runs load it in about a second instead of re-reading the text.
An entry is used only while the file is unchanged, with the same import settings, the
same PhotonTest loader code and the same pandas, NumPy and PyArrow versions; anything
else reads the CSV again. A load that printed a warning is not kept, so every load of
that file warns again. SymInfo files are read on every load. `photontest doctor` shows
the folder.

- `PHOTONTEST_CSV_CACHE=0` turns it off.
- `PHOTONTEST_CSV_CACHE_DIR` moves it (default: the user cache folder, `~/.cache/photontest/csv_cache` on Linux).
- `PHOTONTEST_CSV_CACHE_MAX_BYTES` caps its size (default 4 GiB; the least recently used entries go first).

Deleting the folder is always safe.

## `demo_etf` (built-in)

`data_source="demo_etf"` is a fast, no-network smoke-test dataset.
