# PhotonTest data sources

Start with your own CSV files, the Yahoo Finance loader, or the built-in
synthetic demo. See the [source install](../../README.md#quick-start)
for the `data` extra that adds Yahoo Finance and Parquet support.

PhotonTest backtests run on one DataFrame indexed by `(date, symbol)` with the columns O, H, L, C and V, and use `RunSpec.data_source` to load
data. `run_backtest` also takes the usual other shapes as they are: what `yf.download` returns, dates and symbols in columns (`Date`,
`Datetime` or `Timestamp`; `Symbol` or `Ticker`), symbol before date, the words Open to Volume in any case, no volume, and one
symbol by date only. Anything it would have to guess is refused with the line to type.

Run `photontest-example research-journey --output ./photontest-demo-results` to
check an install offline with synthetic daily and intraday data.

## Quick chooser

- **Use `yfinance:`** (or `yahoo:`, the same thing) for free daily prices without preparing any files.
- **Use CSV paths** for custom datasets or external exports.
- **Use `demo_etf`** for a built-in test dataset.
- **Use `binancevision:`** for daily crypto data in a local cache.

## Check the prices first

A wrong price makes a wrong strategy. `photontest data check` says in plain words what looks wrong. It only tells: it changes no
data and stops no run.

```bash
photontest data check prices.csv --calendar NYSE   # a CSV or Parquet file
photontest data check my.rts                       # the prices a script reads
photontest data check yahoo:SPY,QQQ                # free Yahoo prices
```

In Python it is `pt.data_check(source, calendar="NYSE")`, also for a `(date, symbol)` frame. In PhotonDesk it is the Quality tab of
a file on the Data page. Agents call `data_check`. All four give the same report.

| Looks wrong | What it means |
|---|---|
| Impossible bars | The high is below the low, the open or close is outside them, a price is zero, negative or missing, or the volume is missing or negative. A run stops at such a bar. |
| The same bar twice | Two rows for one symbol and time. A run on the file stops; a script's `Import` takes the first row. |
| One odd bar | The close jumps more than 40% and the next bar is back at the old price, without heavy trading. |
| A new price level overnight | The price opens more than 40% away and stays there, without heavy trading: a split or spin-off the prices do not allow for, or a symbol that another company took over. |

| Good to know | Why it may be right |
|---|---|
| Prices end early | The company left the exchange. With its `DelistDate` (`SymInfoFile` or `DataValueFile`) the symbol is not listed here. |
| Hardly any symbol ever ended | Futures and currencies do not end. A long list of stocks over many years in which hardly anyone left is usually a list of today's members: it leaves out who failed, and every result on it is better than it could have been. Named from 50 symbols and 300 symbol-years on, when fewer than 1 in 200 ended a year; lists that keep their leavers lose 1 to 5 in 100 a year. |
| Days without a bar | A halt, or a day without a trade. |
| Gaps within a day (intraday bars) | Minutes without a trade. A bar counts as due at a time that half of the days have, so a lunch break or a short day is no gap. |
| No volume on any day | An index has none. |
| Empty cells in other columns | The first bars of a running number are often empty. A formula finds no value there. |

- **Real crashes are left out.** A crash or a squeeze comes with heavy trading. A jump is named only when the day traded less than 3
  times its usual shares or value and the move is 3 times the largest of the 20 bars before. On 35,000 US symbols this names about one
  real crash or bankruptcy per 500 symbols and finds most splits left in the prices of liquid stocks. Look at the closes it prints
  before you change anything.
- **Missing days need an exchange.** Give it with `--calendar`: `NYSE`, `LSE`, `TSX`, and `24/7` for crypto. A script's own
  `Calendar` and the US symbols of Yahoo need none. A symbol with gaps on more than 10 occasions is counted, not listed.
- **"Ended"** means that the prices stop more than two weeks before the newest ones, here as on an order sheet. A symbol that is
  only behind shows its missing days instead.
- **The numbers of each column** (filled, lowest, highest, average) are in the Quality tab, and under `columns` in Python and
  `--json`.
- **Prices without volume** are not checked for jumps: a split then looks like a crash.
- **A Test looks too.** When a jump in its prices looks wrong, its notes say so in one line. The repeated runs of Optimize,
  `robust` and walk-forward do not look, nor does a Test on more than 3 million bars.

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
- Live futures books (PhotonOMS on IBKR, daily `next_open` target owners) step on these continuous
  research symbols and trade the broker's dated contract behind each one (`photontest_live/README.md`,
  "Futures books"). A futures book's snapshots keep completed bars only, and an open event decides on
  the previous completed close. Direct IBKR adapters remain unsupported; IBKR goes through PhotonOMS.

### Column-case note (research vs live)

- **Backtests**: `photontest.data.load_flexdata()` normalizes PhotonData output to `O/H/L/C/V`.
- **Live pipeline**: `FlexDataProvider` keeps PhotonData's native lowercase OHLCV and the live adapter normalizes later.

## `yahoo:` or `yfinance:` (free daily prices)

| Where | How |
|---|---|
| In a script | `DataSource: Yahoo` and `IncludeList: SPY, QQQ` in the `Import` section |
| Command line, for a script without `Import` | `photontest -test my.rts --data yahoo:SPY,QQQ` |
| PhotonDesk | Data page: type the symbols, press **Get**, then copy the lines, start a new script or set them as default data |
| Python and agent tools | `run_rts(path, data="yahoo:SPY,QQQ")`, or `data_source="yahoo:SPY,QQQ"` |

- **Prices** are daily and adjusted for splits and dividends: past prices are scaled down for each later dividend.
  Do not also pay dividends as cash.
- **Saved files.** Each symbol is downloaded once, with its whole history, to `~/PhotonTest/data/yahoo`. A later run
  downloads again only after a market close that the file does not hold yet. Yahoo often publishes a close hours after
  the bell; until then a run asks at most once an hour and its notes name each symbol that lacks the last close. A symbol
  whose prices have ended is named as ended.
  Delete a file to download it again.
- **Good history is kept.** If Yahoo sends clearly less history than the file has, the file stays and a warning says so.
- **Today's unfinished bar** is never used.
- **Unknown symbols** stop the run and are named. Without a connection, saved prices still work, with a warning.
- **Old results can move a little:** a new dividend changes all earlier adjusted prices, and Yahoo corrects its data.
  Copy the files elsewhere to reproduce a run exactly. `photontest reference make` therefore refuses Yahoo prices:
  save them to a file first, with `load_saved_yahoo(["SPY"]).to_parquet("prices.parquet")` from `photontest.data`.

It needs the `data` extra: `pip install "photontest[data]"`.

In Python, `pt.load_yfinance("SPY")` downloads one symbol and returns a frame indexed by date.
`pt.load_yfinance(["SPY", "QQQ"])` returns the `(date, symbol)` frame a backtest of several symbols needs, the same as
`pt.load_yfinance_multiple`. Both download every time, take intraday intervals, and leave out the `end` day itself.
An `end` without a `start` returns the whole history up to it.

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

A file needs a header line with the date (`Date`, `Datetime` or `Timestamp`), Open, High, Low and Close; Volume is optional. A file of
several symbols also needs `Symbol` or `Ticker`; without that column the file is one symbol, named after the file.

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
