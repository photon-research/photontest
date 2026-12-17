# Install the PhotonTest backtest beta (old route)

> **Superseded.** PhotonTest now installs from PyPI with one command; see the
> [README quick start](../../README.md#quick-start). This page is kept only for an offline
> beta release folder of wheels made before that.

Use this guide if you already have the beta release folder. This beta is for **backtesting only**.

**Supported install: 64-bit (x86-64) Linux with Python 3.12.** You do not need Rust or a compiler.

Windows is **experimental and not supported**. Its wheel is included, but it has only been checked
under Wine (a Windows emulator on Linux), not on real Windows. See
[Windows (experimental)](#windows-experimental).

The release folder holds:

| File | What it is |
|---|---|
| `photontest-<version>-py3-none-any.whl` | PhotonTest |
| `photon_rust_core-*-manylinux*.whl` | The fast backtest core for Linux (supported) |
| `photon_rust_core-*-win_amd64.whl` | The fast backtest core for Windows (experimental) |
| `AGENTS.md` | Rules for AI agents. Give this to your agent first |
| `RELEASE.txt`, `SHA256SUMS` | The source commit and file checksums |

## Install

Run these inside the release folder on Linux:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install "$(ls photontest-*.whl)[data,research]" photon_rust_core-*manylinux*.whl
```

## Check it

```bash
photontest doctor
photontest reference check
photontest-example research-journey --output ./photontest-demo-results
```

- `photontest doctor` must end with `0 FAIL`.
- `photontest reference check` must end with `0 FAIL, 0 DIFFERENT, 0 ERROR`.
- The demo takes seconds. Its data is synthetic, so its numbers say nothing about a strategy.
- Continue to the demo once both checks pass.

## Your first backtest

Run an RTS script like this:

```bash
photontest -test SCRIPT.rts --core rust_only --output results
```

It prints the period, trades, net profit, annual return, max drawdown, Sharpe and a table by strategy.
The `results` folder gets these files:

| File | What it holds |
|---|---|
| `summary.csv` | The book and each strategy |
| `trades.csv` | Each trade: strategy, symbol, side, entry and exit time, prices, quantity, PnL, commission, funding, exit reason |
| `equity.csv` | Time, equity and drawdown (%) for each bar |
| `strategy_equity.csv` | Each strategy's own equity for each bar (only for a script with two or more strategies) |

A target (DynamicSizing) strategy places no orders of its own: each position it opens and closes again is one
trade, with exit reason `target`.

In `trades.csv`, `commission` is what the script's Commission formula charged. If a script applies
funding through that formula, as a crypto book can, it is included there and `funding` stays empty.
`funding` is filled only for `Settings: Funding`. A negative amount is money received.

The printed max drawdown uses daily closes. `equity.csv` has every bar, so on an hourly book its largest
drawdown can be a little higher. Files the script asks for itself are still written as before.

If the script's `CSVFile` is a Windows path from someone else's computer, such as
`H:\Shared drives\team\bars.csv`, tell PhotonTest where your copy is. Copy the path exactly as the
script writes it. Keep the single quotes:

```bash
photontest -test SCRIPT.rts --core rust_only --output results \
  --bind 'H:\Shared drives\team\bars.csv=/home/me/data/bars.csv'
```

Keep any folder the script reads by a relative path, such as `data/`, beside the script.

For a Python API backtest, pass `options={"core": "rust_only"}` to require the Rust core.
Backtests use Rust by default and can fall back to the Python engine. The Python engine may
spend several minutes compiling on its first run.

## Upgrade

Make a new virtual environment and install both wheels from the new release folder. Beta builds can
share a version number, so installing over an old environment may keep the old Rust core.
Then run the commands under [Check it](#check-it).

## Known limits

- Large hourly datasets can use many gigabytes of memory. Measure one run before running several at once.
- Some RealTest rules need changes. For example, on hourly data PhotonTest can drop an order placed
  on the last bar before a gap where RealTest fills it on the first bar back.
- An `ExitRule` that reads a symbol across a gap uses that symbol's last close.
- A stored ATR can begin one bar later than a native literal count.
- When the data grid lacks a session's final hourly bar, a daily strategy's stop or limit exit
  commission can read the previous day's value.
- A `FillPrice` commission on an entry that fills on a split bar can differ between the Python
  loop and its compiled loop. Missing supplied daily bars can fail on the Python engine.
- PhotonTest uses a 365-day annualization basis for crypto Sharpe.

## Windows (experimental)

This route is not supported. It has only been checked under Wine with NumPy 2.0.2, and it has never
run on real Windows. Do not rely on its results until `photontest doctor` and
`photontest reference check` pass on your machine. In PowerShell, inside the release folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
$pt = (Get-ChildItem photontest-*.whl).Name
$core = (Get-ChildItem photon_rust_core-*win_amd64.whl).Name
python -m pip install "${pt}[data,research]" $core
```

Then run the three commands under [Check it](#check-it).

## Not in this beta

- Live or paper trading.
- Support for Windows. The Windows wheel is experimental.
- Market data. You supply your own.
- macOS and ARM prebuilt cores. On those, build from a source checkout with Rust.
- A drop-in RealTest replacement. See [Known limits](#known-limits).
