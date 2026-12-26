# PhotonTest

<p align="center"><img src="https://photonresearch.dev/logo-192.png" alt="Photon Research logo" width="96" height="96"></p>

<!-- mcp-name: io.github.photon-research/photontest -->

**Backtest all your trading strategies in one account. Then trade them on the
same engine.**

[![PyPI](https://img.shields.io/pypi/v/photontest?color=b5341f)](https://pypi.org/project/photontest/)
[![Python](https://img.shields.io/pypi/pyversions/photontest?color=1b1b1b)](https://pypi.org/project/photontest/)
[![License: MIT](https://img.shields.io/badge/license-MIT-1b1b1b)](https://github.com/photon-research/photontest/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/photon-research/photontest/blob/main/examples/notebooks/photontest_quickstart.ipynb)

PhotonTest is a fast, free, open-source backtester for whole portfolios of
strategies, on Linux, Windows and macOS. It comes with robustness tests, data
connectors and a desktop app. Live trading is PhotonLive Pro, sold separately
with a free 30-day trial.

[Website](https://photonresearch.dev/photontest) · [Docs](https://photonresearch.dev/photontest/docs) · [Guides](https://photonresearch.dev/photontest#guides) · [Four free portfolios](https://photonresearch.dev/photontest#subscribe) · [Discussions](https://github.com/photon-research/photontest/discussions)

![PhotonDesk with the Classic ETF Portfolio: five strategies, the whole account in black and SPY dashed](https://raw.githubusercontent.com/photon-research/photontest/main/docs/assets/photondesk_flagship_book.png)

*Classic ETF Portfolio at Leverage 1.5, which borrows at times. Backtest,
February 2007 to 24 December 2026, costs and interest included. Strategy lines
are scaled to the same risk.*

- **A whole portfolio, tested as one account.** Run dozens of strategies across
  hundreds of stocks, ETFs, futures or crypto pairs together, on daily or
  intraday bars. They share cash, position limits and rebalancing.
- **Results you can trust.** Rules that directly ask for future prices are
  refused. Trading costs, borrowing and cash limits are part of the test. Stock
  tests can use the
  [index members of each date](https://photonresearch.dev/photontest/sp500-survivorship-bias).
  Robustness tests show what happens when you change the numbers in a script.
- **What you tested is what trades.** With PhotonLive Pro, orders come from the
  same strategy file and the same engine, on paper or real accounts. It runs
  unattended, with restart recovery, alerts and a kill switch, on Alpaca,
  Binance USD-M perpetuals and, through PhotonOMS, Interactive Brokers.
- **First result in minutes.** One line installs it, one command runs a real
  five-strategy portfolio on free prices. A 20-year daily test of the S&P 500
  (about 850 stocks and 10,000 trades) takes about 5 seconds on a laptop.

## Two strategies, one account

This is a complete script. Two strategies share $100,000 and never borrow, so
when both want the same cash, one of them waits.
[Install PhotonTest](#quick-start), then save this as `two_rules.rts`:

```text
Import:
    DataSource: Yahoo
    IncludeList: SPY, QQQ, TLT, GLD
    StartDate: 2005-01-01

Settings:
    BarSize: Daily
    AccountSize: 100000
    AccountType: Cash

Data:
    Line: MA(C, 200)

Strategy: Dip        // stocks: two lower closes in an uptrend, out on a bounce
    Side: Long
    EntrySetup: (Symbol = $SPY or Symbol = $QQQ) and C > Line and C < C[1] and C[1] < C[2]
    ExitRule: C > MA(C, 5) or BarsHeld >= 5
    QtyType: Percent
    Quantity: 50
    MaxPositions: 2
    Slippage: 0.0002 * FillPrice

Strategy: Trend      // bonds and gold: hold while above the 200-day average
    Side: Long
    EntrySetup: (Symbol = $TLT or Symbol = $GLD) and C > Line
    ExitRule: C < Line
    QtyType: Percent
    Quantity: 50
    MaxPositions: 2
    Slippage: 0.0002 * FillPrice

Benchmark: SPY
    Side: Long
    EntrySetup: Symbol = $SPY
    ExitRule: 0
    QtyType: Percent
    Quantity: 100
```

```bash
photontest -test two_rules.rts --output two_rules_result
```

| October 2005 to 24 December 2026, strategies after costs | Annual return | Worst drop | Sharpe |
|---|---:|---:|---:|
| Both strategies in one account | 8.0% | 16% | 0.73 |
| SPY, bought and held | 11.1% | 55% | 0.64 |

The report shows the account, each strategy's result, and the best and worst
trades. Every trade is in `trades.csv` beside it.
[Scripts on one page](https://github.com/photon-research/photontest/blob/main/docs/guides/SCRIPTS_ON_ONE_PAGE.md)
explains the words. Prefer Python? The [Python API](https://github.com/photon-research/photontest/blob/main/docs/guides/QUICK_START.md)
runs on the same engine, and `pt.backtest_weights(weights, prices)` tests a
table of target weights you already have.

## Quick start

One line installs everything, without admin rights. Or ask your AI assistant
to run it for you.

**macOS and Linux**, in a terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
```

**Windows 10 or 11**, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/photon-research/photontest/main/install.ps1 | iex"
```

**In your own Python project** (3.10 or newer):

```bash
python -m pip install "photontest[data]" photon-rust-core
photontest doctor            # checks the install
```

<details>
<summary>What the installer does, upgrade, remove, AI agents</summary>

It gets [uv](https://docs.astral.sh/uv/) (a Python installer) if you do not have
it, Python 3.12, PhotonTest with PhotonDesk and the MCP server, and the prebuilt
Rust core, then checks the install. It takes a few minutes. On Windows and macOS
it runs the sample book on free prices, adds a PhotonDesk icon and opens
PhotonDesk. On Linux it runs the sample book once on made-up prices; start
PhotonDesk with `photondesk`.

- Upgrade: `uv tool upgrade photontest`.
- Remove: `photontest shortcut --remove` (Windows and macOS), then
  `uv tool uninstall photontest`.
- Read the scripts first if you like: [install.sh](https://github.com/photon-research/photontest/blob/main/install.sh),
  [install.ps1](https://github.com/photon-research/photontest/blob/main/install.ps1).
- An agent running the installer without a screen sets `PHOTONTEST_NO_DESK=1`.
- No Python 3.12 for the `pip` way? `uv venv --seed --python 3.12` makes one.

</details>

### Your first backtest: one command

```bash
photontest quickstart
```

It downloads free daily prices for nine ETFs from Yahoo Finance (no account or
key), runs the **Classic ETF Portfolio** and opens a report. Five textbook rules
share one account: a monthly rotation across eight funds, a switch between
stocks and bonds, a bond and gold trend, and two month-end bond trades.

A run on 25 December 2026 ($100,000 start, February 2007 to 24 December 2026,
costs and interest included):

| | Annual return | Worst drop | Sharpe |
|---|---:|---:|---:|
| Classic ETF Portfolio (Leverage 1.5, borrows at times) | 11.7% | 17.3% | 1.00 |
| The same at two thirds of the size (`--leverage 1`) | 8.2% | 11.6% | 1.05 |
| SPY, bought and held | 10.5% | 55.2% | 0.61 |
| The rotation's eight funds in equal parts | 7.2% | 35.3% | 0.64 |

![The quickstart report: Classic ETF Portfolio against SPY](https://raw.githubusercontent.com/photon-research/photontest/main/docs/assets/quickstart_report.png)

<details>
<summary>The five rules, the borrowing and the costs</summary>

| Part | Share | Rule |
|---|---:|---|
| Rotation | 40% | each month, the three best of eight stock, bond, gold and commodity ETFs by their 1, 3, 6 and 12 month returns, only if above zero (else short-term Treasuries) |
| SPY or TLT | 10% | each month, whichever of SPY and TLT rose more over three months |
| Bond and gold trend | 15% | TLT and GLD, each held while above its 200-day average |
| TLT month-end | 20% | hold TLT over the last five sessions of each month |
| IEF month-end | 20% | hold IEF (7-10 year Treasuries) over the last five sessions of each month |

The shares are at Leverage 1; the book runs at Leverage 1.5, so every part is
1.5 times as big. The monthly and trend parts trade at the next open; the two
month-end parts buy and sell at the close (a market-on-close order sent just
before the bell). When the parts add up to more than the account holds, the
book borrows at 5% a year (about 30% of days, at most 1.67 times the account
at any close in this test). That needs a margin account. Every fill
pays 1 basis point (0.01%) of slippage plus $0.0035 a share, as at a low-cost
broker.

From 2018 the book made 11.6% a year (Sharpe 0.99) against SPY's 13.7%. It
trailed SPY in 11 of 18 full years and held up better in 2008, 2018 and 2022,
the years SPY fell. In a run a week earlier it made 10.9% at three times the
slippage (0.03%) plus $0.005 a share, and 11.1% with every trade one session
later. Your numbers will differ a little: Yahoo revises old prices and each
month adds new ones.

No internet? `photontest quickstart --offline` runs the same book on made-up
prices, labeled as such in the terminal and the report.

</details>

### See it in PhotonDesk

```bash
photondesk
```

The PhotonDesk desktop app runs on your computer and opens in your browser with
the same book. Change a rule and press Ctrl+Enter to run it again, compare runs,
look at every trade and test how much the result depends on one setting. After a
`pip` install, add it with `python -m pip install "photontest[gui]"`.

## Guides with full tests

Each answers one question with a script you can rerun:

- [Backtest many strategies in one account](https://photonresearch.dev/photontest/multi-strategy-backtest)
- [Combine trading strategies into one portfolio](https://photonresearch.dev/photontest/combine-trading-strategies)
- [Multi-asset backtesting in Python: stocks, futures, crypto](https://photonresearch.dev/photontest/multi-asset-backtesting-python)
- [Portfolio backtesting in Python](https://photonresearch.dev/photontest/portfolio-backtesting-python)
- [Backtest a rule on many stocks at once](https://photonresearch.dev/photontest/backtest-multiple-stocks)
- [Backtest a strategy with Claude or ChatGPT](https://photonresearch.dev/photontest/backtest-with-claude)
- [Find the look-ahead](https://colab.research.google.com/github/photon-research/photontest/blob/main/examples/notebooks/look_ahead.ipynb), a notebook lesson on random prices

## More that is free

- **AI agents.** An MCP server and command-line tools with JSON output. See below.
- **RealTest-style scripts.** Many existing `.rts` scripts run as they are. See below.
- **Order sheets.** `photontest -orders` writes the orders for the next session,
  for you to place by hand. `photontest evening` makes them each evening
  [from what you really hold](https://github.com/photon-research/photontest/blob/main/docs/guides/EVENING_RUN.md).
- **Weight books.** [Build target weights](https://github.com/photon-research/photontest/blob/main/docs/guides/WEIGHT_BOOKS.md)
  from small Python functions.
- **Your own code and data.** Indicators in Python or Rust, bars from any source
  you can read into pandas: `photontest -test strategy.rts --data ./daily_bars.parquet`.
- **Share a result.** `photontest share` makes a [web page from a finished run](https://github.com/photon-research/photontest/blob/main/docs/guides/QUICK_START.md#share-a-result-by-link).
  It shows you what would go out, and asks first.

## Use it from an AI agent (MCP)

[![PhotonTest MCP server](https://glama.ai/mcp/servers/photon-research/photontest/badges/score.svg)](https://glama.ai/mcp/servers/photon-research/photontest)

```bash
claude mcp add photontest -- photontest mcp --profile rts
```

Other MCP clients run the same `photontest mcp --profile rts` command. This
profile has the script tools, which is what most agents need; leave it out for
every tool. After a `pip` install, add the server with
`python -m pip install "photontest[mcp]"`.

- Claude Code plugin (the [backtesting skill](https://github.com/photon-research/photontest/blob/main/skills/photontest-backtest/SKILL.md)
  and the MCP server together): `/plugin marketplace add photon-research/photontest`, then
  `/plugin install photontest@photon-research`. Other agents: `npx skills add photon-research/photontest`.
- Docs for agents: [llms.txt](https://github.com/photon-research/photontest/blob/main/llms.txt), the [agent guide](https://github.com/photon-research/photontest/blob/main/docs/agent/README.md)
  and the [cookbook](https://github.com/photon-research/photontest/blob/main/docs/agent/COOKBOOK.md).
- With PhotonLive Pro, the tools that change live trading stay off until you
  switch them on.

## Coming from RealTest

PhotonTest's script features cover a documented subset of the RealTest
language and run with PhotonTest's own rules. Many scripts run as they are. Check a script first:

```bash
photontest rt-audit strategy.rts
```

The [RealTest import guide](https://github.com/photon-research/photontest/blob/main/docs/guides/IMPORT_REALTEST_SCRIPT.md) walks through
a full import, and [PhotonTest and RealTest-style scripts](https://github.com/photon-research/photontest/blob/main/docs/PHOTONTEST_AND_REALTEST.md)
lists the rules PhotonTest applies and what it does not support.

PhotonTest is not affiliated with RealTest or its maker.

## How it compares

No single backtester is best for everyone. All six can run several strategies in
one account; they differ in focus. This is a short reading of each project's own
docs, December 2026.

| If you want | Look at |
|---|---|
| Several strategies in one account, with shared cash and costs, as `.rts` scripts or Python | **PhotonTest** |
| Many settings of one rule tested fast, in NumPy style | vectorbt |
| Event-driven trading on many venues, crypto and brokers | NautilusTrader |
| A Python library with years of examples | backtrader |
| A cloud platform with many brokers and options | QuantConnect LEAN |
| Crypto first, with a self-hosted dashboard | Jesse |

The [full comparison](https://photonresearch.dev/photontest/compare) covers
licenses, live trading, markets and platforms, and links each tool's own docs.

## Free and paid

| | Free, MIT license | PhotonLive Pro, paid |
|---|---|---|
| What | everything in this repository | the live part, in a private repository for buyers |
| Backtests, robustness tests, PhotonDesk, MCP server, order sheets | yes, for commercial use too | yes |
| Paper and live trading on your own server | | Alpaca, Binance USD-M, and Interactive Brokers through PhotonOMS |
| Several books on one account, live screens and live tools | | yes |
| Trial | | free for 30 days, and paper trading stays free after it; real money needs a license: write to photonresearchhq@gmail.com |

## What it covers

- US stocks and ETFs, futures and crypto, on daily and intraday bars.
- Options, FX, bonds and multi-currency portfolios are not covered.
- Runs on Windows 10/11 (x64; ARM PCs run the x64 build), macOS (Apple
  Silicon and Intel) and Linux x86-64; live trading (PhotonLive Pro) runs on a
  Linux server. PhotonTest and its Rust core run on Python 3.10 and newer.
- You bring the market data: your own files, a supported download, or
  [PhotonData](https://github.com/photon-research/photondata) (`pip install photondata`;
  after the one-command install, `uv tool install --upgrade --python 3.12
  "photontest[data,gui,mcp]" --with photon-rust-core --with photondata`).
  See [data sources](https://github.com/photon-research/photontest/blob/main/docs/data/DATA_SOURCES.md).

## Documentation

- [Which way should I use?](https://github.com/photon-research/photontest/blob/main/docs/guides/WHICH_WAY.md) Script, Python, desktop app or AI agent, and the words used here
- [Quick start with Python](https://github.com/photon-research/photontest/blob/main/docs/guides/QUICK_START.md)
- [Scripts on one page](https://github.com/photon-research/photontest/blob/main/docs/guides/SCRIPTS_ON_ONE_PAGE.md), then the full [RTS language guide](https://github.com/photon-research/photontest/blob/main/docs/RTS_LANGUAGE.md) and [expression reference](https://github.com/photon-research/photontest/blob/main/docs/reference/DSL_REFERENCE.md)
- [Examples](https://github.com/photon-research/photontest/blob/main/examples/README.md), more books and recipes
- [Can I trade my style with this?](https://github.com/photon-research/photontest/blob/main/docs/LIMITATIONS.md) What PhotonTest does well and what it cannot do
- [Selector-first guide](https://github.com/photon-research/photontest/blob/main/docs/guides/SELECTOR_FIRST_GUIDE.md) for ranking a stock universe before testing entries
- [PhotonDesk](https://github.com/photon-research/photontest/blob/main/photondesk/README.md), [supported platforms](https://github.com/photon-research/photontest/blob/main/docs/SUPPORTED_PLATFORMS.md), [setup from source](https://github.com/photon-research/photontest/blob/main/SETUP.md)
- [All documents](https://github.com/photon-research/photontest/blob/main/docs/CURRENT_DOCUMENT_MAP.md), [contributing](https://github.com/photon-research/photontest/blob/main/CONTRIBUTING.md), [legal](https://photonresearch.dev/legal)

Release news and the four free portfolios by email: [photonresearch.dev/photontest](https://photonresearch.dev/photontest#subscribe)
