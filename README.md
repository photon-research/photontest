# PhotonTest

**Backtest it. Trade it. Same engine, on your own Linux server.**

PhotonTest is a free, open-source backtester for systematic traders. Test a
whole portfolio of strategies, then print the next session's orders as an order
sheet. When you want the same engine to place the orders on a server, that is
PhotonLive Pro, sold separately with a free 30-day trial. No Windows desktop to
keep open, nobody clicking buttons, and your AI agent can run it too.

- **Linux first, headless.** Runs on a plain server or a cloud box. No Windows
  VM, no Windows app that has to stay open. Every run works from the command
  line, so it fits a scheduled job.
- **Order sheets, free.** `photontest -orders` writes the orders a book wants
  for the next session, for you to place by hand.
- **Live trading in PhotonLive Pro.** The live daemon steps the backtest engine
  itself, so what you tested is what trades. It connects to Alpaca (US stocks
  and ETFs), Binance USD-M perpetuals and, through PhotonOMS, Interactive
  Brokers, on paper and live accounts. It runs unattended: a built-in
  scheduler, restart recovery, broker reconciliation, alerts by Telegram, email
  or webhook, and a kill switch. PhotonOMS lets several books share one broker
  account. The live module is newer than the backtester and bugs are possible,
  so run it on paper first and watch it every trading day.
- **Built for AI agents.** Command-line tools with JSON output, a Python API,
  an MCP server and docs for agents ([llms.txt](llms.txt) and the
  [agent cookbook](docs/agent/COOKBOOK.md)). With PhotonLive Pro, the MCP tools
  that change live trading stay off until you switch them on.

![PhotonDesk running the Classic ETF Portfolio from photontest quickstart](docs/assets/photondesk_flagship_book.png)

## What you get

- **Scripts or Python.** Run `.rts` scripts, many existing RealTest scripts
  included, or use the Python API.
- **Open and extendable.** Write your own indicators in Python or Rust, load
  bars from any source you can read into pandas, and code your own entry and
  exit rules in Python. The rest is readable source you can change.
- **Portfolios, not just single strategies.** Several strategies share one
  account, with cash, position limits, target weights and rebalancing.
- **Fast, on daily or intraday bars.** On the Rust core, daily-bar backtests
  usually finish in seconds. Intraday tests run on minute or hourly bars.
- **PhotonDesk desktop app** (it runs locally and opens in your browser) for
  editing, running, comparing and charting backtests.
- **AI tool support** through an MCP server, so coding assistants can run and
  check backtests.
- **Honest limits.** Known look-ahead functions and future bar offsets in
  scripts are refused, and [known limitations](docs/LIMITATIONS.md) are written
  down.

## Quick start

You need Linux x86-64, Python 3.12, Git, a C compiler and a
[Rust toolchain](https://rustup.rs/).

```bash
git clone https://github.com/photon-research/photontest.git
cd photontest
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[data,research]"
python -m pip install ./rust_core   # builds the fast Rust core: a few minutes

photontest doctor            # checks the install
photontest reference check   # runs two reference backtests
```

### Your first backtest: one command

```bash
photontest quickstart
```

It downloads free daily prices for nine ETFs from Yahoo Finance (no account or
key, about 10 seconds), runs the **Classic ETF Portfolio** on the Rust core and
writes a report: `~/PhotonTest/reports/classic_etf_portfolio/report.html`. On a
desktop it opens in your browser.

What the book does: six textbook rules share one account.

| Part | Share | Rule |
|---|---:|---|
| Rotation | 40% | each month, the three best of eight stock, bond, gold and commodity ETFs by their 1, 3, 6 and 12 month returns, only if above zero (else short-term Treasuries) |
| SPY or TLT | 10% | each month, whichever of SPY and TLT rose more over three months |
| Bond and gold trend | 15% | TLT and GLD, each held while above its 200-day average |
| QQQ dip | 20% | buy QQQ at the close after a sharp short drop, sell on the first close above the prior day's high |
| Weak close | 20% | buy SPY or QQQ at a close in the bottom fifth of the day's range, sell at the next close |
| TLT month-end | 20% | hold TLT over the last five sessions of each month |

The monthly and trend parts trade at the next open; the three short trades
trade at the close that signals them (a market-on-close order sent just
before the bell; the last minutes can change the signal). The shares add up to
more than 100% only when the short trades overlap; then the book borrows (about
4% of days, at most 1.29 times the account at any close in this test) at 5% a
year. That needs a margin account, and
losses grow with borrowing as gains do. Every fill pays 1 basis point (0.01%)
of slippage and no commission, as at a commission-free broker.

Our run on 2026-12-16 (prices to 2026-12-14; test February 2007 to December
2026, $100,000 start, costs and interest included):

| | Annual return | Worst drop | Sharpe |
|---|---:|---:|---:|
| Classic ETF Portfolio | 11.0% | 11.6% | 1.19 |
| SPY, bought and held | 10.2% | 55.2% | 0.59 |
| The rotation's eight funds in equal parts | 7.1% | 35.3% | 0.64 |

From 2018 the book made 10.8% a year (Sharpe 1.11) against SPY's 13.0%. It
trailed SPY in 12 of 18 full years and held up better in 2008, 2018 and 2022,
the years SPY fell. At 3 basis points plus $0.005 a share it made 9.9%; with
every trade one session later, 9.2%. At leverage 1.5 (every part half as big
again) it made 16.0% with a 17.3% worst drop. We wrote the rules down before
testing them and tried twelve versions, aiming for a Sharpe ratio of about 1.
No years were held back, so every year shown was seen while picking; a book
picked that way usually does worse on new data. The report says how it was picked. Your numbers will differ
a little: Yahoo revises old prices and each month adds new ones.
Past results, not a recommendation.

![The quickstart report: Classic ETF Portfolio against SPY](docs/assets/quickstart_report.png)

No internet? `photontest quickstart --offline` runs the same book on made-up
prices, labeled as such in the terminal and the report.

### See it in PhotonDesk

PhotonDesk, the desktop app (it runs locally and opens in your browser), opens
the same book on its first start. Its built frontend ships with the source, so
no Node.js is needed:

```bash
python -m pip install -e ".[gui]"
photondesk
```

Press Ctrl+Enter to run the book. Change a rule and run it again.

### Next steps

- AI agents: `photontest quickstart --json`, or the MCP server's `run_quickstart`
  tool (`python -m pip install -e ".[mcp]"`, then
  `photontest-mcp --profile rts --data-root DIR`).
  See the [agent guide](docs/agent/README.md).
- The same book in Python: `python -m examples.quickstart.classic_etf_portfolio`.
  It runs both versions and prints them side by side.
- An ETF rotation book that saves trades and a chart under `results/`:
  `python -m pip install -e ".[plot]"`, then
  `(cd examples/rts/etf_rotation_demo && python run_demo.py)`.
- More books and recipes: the [examples](examples/README.md).
- Your own script on your own data (for a script without its own `DataFile`
  line; `--bind SOURCE=LOCAL` maps one):

```bash
photontest -test strategy.rts --data ./daily_bars.parquet --output ./results
```

Install problems, the prebuilt beta and Windows notes are in the
[setup guide](SETUP.md) and the [beta install guide](docs/guides/BETA_INSTALL.md).
The backtest beta covers backtesting only.

## Coming from RealTest

PhotonTest's RealTest features cover a documented subset of the language, and
many RealTest scripts run as they are. Check a script first:

```bash
photontest rt-audit strategy.rts
```

The [RealTest import guide](docs/guides/IMPORT_REALTEST_SCRIPT.md) walks through
a full import, and the [compatibility guide](docs/reference/REALTEST_COMPATIBILITY.md)
lists what is supported and where results can differ.

## Free and paid

- **Free (MIT license):** everything in this repository. Backtesting,
  research, order sheets and commercial use of backtests are all free.
- **PhotonLive Pro** (paid, with a free 30-day trial): paper and live trading
  on your own server with Alpaca, Binance USD-M and, through PhotonOMS,
  Interactive Brokers; unattended runs; PhotonOMS for several books on one
  account; and the live screens in PhotonDesk and live tools in the MCP server.
  It is not in this repository: it installs on top of it, under its own
  license. Write to photonresearchhq@gmail.com for a trial.

## Current limits

- Daily US equities and ETFs are the simplest starting point and the
  best-covered case. Futures, crypto and intraday work with narrower data and
  execution coverage.
- Options, FX, bonds and multi-currency portfolios remain unsupported or incomplete.
- Linux x86-64 is the tested platform. Core package and PhotonDesk backend support Python 3.10+;
  the Rust core requires 3.12 or newer.
- You bring the market data: your own files or a supported download.
  See [data sources](docs/data/DATA_SOURCES.md).

## Documentation

- [Documentation index](docs/CURRENT_DOCUMENT_MAP.md)
- [Quick start with Python](docs/guides/QUICK_START.md)
- [Examples](examples/README.md)
- [RTS language guide](docs/RTS_LANGUAGE.md) and [expression reference](docs/reference/DSL_REFERENCE.md)
- [Selector-first guide](docs/guides/SELECTOR_FIRST_GUIDE.md) for ranking a stock universe before testing entries
- [PhotonDesk](photondesk/README.md) and the [AI agent guide](docs/agent/README.md)
- [Contributing](CONTRIBUTING.md)
