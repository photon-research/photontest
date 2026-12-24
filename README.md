# PhotonTest

<p align="center"><img src="https://photonresearch.dev/logo-192.png" alt="Photon Research logo" width="96" height="96"></p>

<!-- mcp-name: io.github.photon-research/photontest -->

**Test your whole portfolio. Then let the same engine trade it.**

PhotonTest is a fast, free, open-source backtester for people who trade rules,
not hunches. Run many strategies on many instruments in one account, on Linux,
Windows or macOS. When you want the same engine to place the orders on a
server, that is PhotonLive Pro, sold separately with a free 30-day trial.

- **A whole portfolio, tested as one account.** Run dozens of strategies across
  hundreds of stocks, ETFs, futures or crypto pairs together, on daily or
  intraday bars. They share cash, position limits, target weights and
  rebalancing.
- **Results you can trust.** Rules that directly ask for future prices are
  refused. Trading costs, borrowing and cash limits are part of the test. Stock
  tests can use the
  [index members of each date](https://photonresearch.dev/photontest/sp500-survivorship-bias).
  The Robustness tab in PhotonDesk shows what happens to the result when you
  change the numbers in your script.
- **What you tested is what trades.** In PhotonLive Pro, live orders come from
  the same strategy file and the same engine, on paper or real accounts. It
  runs unattended, with restart recovery, alerts and a kill switch, on Alpaca,
  Binance USD-M perpetuals and, through PhotonOMS, Interactive Brokers.
- **First result in minutes.** One line installs it and `photontest quickstart`
  runs a five-strategy portfolio on free prices. A 20-year daily backtest of
  the S&P 500 (about 850 stocks and 10,000 trades) takes about 5 seconds on a
  laptop.

![PhotonDesk running the Classic ETF Portfolio from photontest quickstart](https://raw.githubusercontent.com/photon-research/photontest/main/docs/assets/photondesk_flagship_book.png)

**Free: four ETF portfolios, ready to run.** The full rules, the scripts and
the results after costs, flat years included, sent to you by email:
[get the four portfolios](https://photonresearch.dev/photontest#subscribe).

## Also included

- **Scripts or Python.** Run `.rts` scripts, many existing RealTest scripts
  included, or use the Python API.
- **Weights, too.** Already have a table of target weights? `pt.backtest_weights(weights, prices)` tests it.
  [Weight books](https://github.com/photon-research/photontest/blob/main/docs/guides/WEIGHT_BOOKS.md) build the weights from small Python functions.
- **PhotonDesk desktop app** (it runs locally and opens in your browser) for
  editing, running, comparing and charting backtests.
- **Built for AI agents.** An MCP server, command-line tools with JSON output
  and docs for agents ([llms.txt](https://github.com/photon-research/photontest/blob/main/llms.txt) and the
  [agent cookbook](https://github.com/photon-research/photontest/blob/main/docs/agent/COOKBOOK.md)). With PhotonLive Pro, the MCP tools
  that change live trading stay off until you switch them on.
- **Order sheets, free.** `photontest -orders` writes the orders a book wants
  for the next session, for you to place by hand. `photontest evening` makes them each evening
  [from what you really hold](https://github.com/photon-research/photontest/blob/main/docs/guides/EVENING_RUN.md).
- **Yours to run and change.** It works on your own computer or a plain Linux
  server, from the command line if you like. Write your own indicators in
  Python or Rust, load bars from any source you can read into pandas, and code
  your own entry and exit rules in Python.

## Quick start

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/photon-research/photontest/blob/main/examples/notebooks/photontest_quickstart.ipynb)
Try it in your browser first: the Colab notebook installs PhotonTest, runs the quickstart book on free daily
prices, and changes one rule to compare. Nothing to install on your computer.
A second notebook is a lesson: [find the look-ahead](https://colab.research.google.com/github/photon-research/photontest/blob/main/examples/notebooks/look_ahead.ipynb)
in a backtest that makes money on random prices.

One line installs everything, without admin rights. Or ask your AI assistant
to run it for you.

**Windows 10 or 11.** Press the Windows key, type `PowerShell`, open it, paste
this line and press Enter:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/photon-research/photontest/main/install.ps1 | iex"
```

**macOS** (Apple Silicon or Intel). Open Terminal (Applications, Utilities),
paste this line and press Enter. **Linux** (x86-64): the same line.

```bash
curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
```

It gets [uv](https://docs.astral.sh/uv/) (a Python installer) if you do not have
it, Python 3.12, PhotonTest with PhotonDesk and the MCP server, and the prebuilt
Rust core, then checks the install. On Windows and macOS it runs the sample book
on free daily ETF prices, adds a PhotonDesk icon (Start menu and Desktop on
Windows, Applications on macOS) and opens PhotonDesk, which runs the sample
book for you. PhotonDesk runs in a window of its own: close that window to stop
it, and start it again from the icon. On Linux it runs the sample book once on
made-up prices; start PhotonDesk with `photondesk`. It takes a few minutes.

`uv tool upgrade photontest` upgrades it. To remove it: `photontest shortcut
--remove` (Windows and macOS), then `uv tool uninstall photontest`. The scripts
are [install.ps1](https://github.com/photon-research/photontest/blob/main/install.ps1)
and [install.sh](https://github.com/photon-research/photontest/blob/main/install.sh)
in this repository; read them first if you like. An agent running the installer
without a screen sets `PHOTONTEST_NO_DESK=1` first. To give an AI agent the MCP
server afterwards: `claude mcp add photontest -- photontest mcp --profile rts`
(other MCP clients run the same `photontest mcp --profile rts` command).

To use the Python API in your own project, install into a Python 3.12 or 3.13
virtual environment instead (no Python 3.12? `uv venv --seed --python 3.12`
makes one):

```bash
python -m pip install "photontest[data]" photon-rust-core
photontest doctor            # checks the install
```

### Your first backtest: one command

```bash
photontest quickstart
```

It downloads free daily prices for nine ETFs from Yahoo Finance (no account or
key, about 10 seconds), runs the **Classic ETF Portfolio** on the Rust core and
writes a report: `~/PhotonTest/reports/classic_etf_portfolio/report.html`. On a
desktop it opens in your browser.

What the book does: five textbook rules share one account.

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

Our run on 2026-12-18 (prices to 2026-12-17; test February 2007 to December
2026, $100,000 start, costs and interest included):

| | Annual return | Worst drop | Sharpe |
|---|---:|---:|---:|
| Classic ETF Portfolio | 11.7% | 17.3% | 1.01 |
| SPY, bought and held | 10.4% | 55.2% | 0.60 |
| The rotation's eight funds in equal parts | 7.2% | 35.3% | 0.64 |

From 2018 the book made 11.7% a year (Sharpe 1.00) against SPY's 13.4%. It
trailed SPY in 11 of 18 full years and held up better in 2008, 2018 and 2022,
the years SPY fell. At 3 basis points plus $0.005 a share it made 10.9%; with
every trade one session later, 11.1%. At Leverage 1 (every part two thirds as
big) it made 8.2% with an 11.6% worst drop, and
`photontest quickstart --leverage 1` writes that report. Your numbers will differ
a little: Yahoo revises old prices and each month adds new ones.

![The quickstart report: Classic ETF Portfolio against SPY](https://raw.githubusercontent.com/photon-research/photontest/main/docs/assets/quickstart_report.png)

No internet? `photontest quickstart --offline` runs the same book on made-up
prices, labeled as such in the terminal and the report.

### See it in PhotonDesk

After `photontest quickstart`, PhotonDesk, the desktop app (it runs locally and
opens in your browser), opens the same book on its first start and runs it.
The one-line install includes it and adds its icon; after a `pip` install, add
it with `python -m pip install "photontest[gui]"` (`photontest shortcut` adds
the icon).

```bash
photondesk
```

Change a rule and press Ctrl+Enter to run it again.

### Share a result by link

```bash
photontest share ~/PhotonTest/reports/classic_etf_portfolio   # or a -test --output folder, or a script.rts
```

It prints what would go out (chart, key numbers, settings, a trade summary; never your data, trade list, account size
or file paths). `--with-script` also sends the script as you wrote it, with its AccountSize, file names and comments. It saves the exact data as a file you can read, asks, and then
gives you a link on photonresearch.dev with a "Made with PhotonTest" page. Names you never want published go one per
line in `~/.config/photontest/share_blocklist.txt` on Linux (or the file `PHOTONTEST_SHARE_BLOCKLIST` names); a share
that contains one is refused. With the `share` extra (`python -m pip install -e ".[share]"`, which adds Pillow) link
previews in chat apps and X show that result's own chart. The command also prints a badge line for a README or a post.
Anyone with the link can see it; search engines are asked to leave it out unless you add `--public`. Add
`--with-script` so others can run it with `photontest share rerun ID`, or `--hide-symbols`. Pages use the
photonresearch.dev paper look; `--theme dark` gives a dark page. `photontest share list`
and `photontest share delete ID` manage your links. PhotonDesk has a Share button on every finished run, and agents
can prepare a page with the MCP tool `share_preview`; they can publish it only when you started the server with
`--enable-sharing`.

### Next steps

- Your own idea: [Scripts on one page](https://github.com/photon-research/photontest/blob/main/docs/guides/SCRIPTS_ON_ONE_PAGE.md)
  has a complete short script on free prices, the twenty words used most, and when orders fill.
- Script, Python, desktop app or AI agent? [Which way should I use?](https://github.com/photon-research/photontest/blob/main/docs/guides/WHICH_WAY.md)
  says which to pick, and explains 20 words we use.
- AI agents: `photontest quickstart --json`, or the MCP server's `run_quickstart`
  tool (`photontest-mcp --profile rts --data-root DIR`; after a `pip` install,
  add it with `python -m pip install "photontest[mcp]"`).
  See the [agent guide](https://github.com/photon-research/photontest/blob/main/docs/agent/README.md).
- Claude Code plugin (the [backtesting skill](https://github.com/photon-research/photontest/blob/main/skills/photontest-backtest/SKILL.md)
  and the MCP server together): `/plugin marketplace add photon-research/photontest`, then
  `/plugin install photontest@photon-research`. Other agents: `npx skills add photon-research/photontest`.
- More books and recipes: the [examples](https://github.com/photon-research/photontest/blob/main/examples/README.md). They run from a
  clone of this repository (see the [setup guide](https://github.com/photon-research/photontest/blob/main/SETUP.md)), for example the
  same book in Python: `python -m examples.quickstart.classic_etf_portfolio`.
- Your own script on your own data (for a script without its own `DataFile`
  line; `--bind SOURCE=LOCAL` maps one):

```bash
photontest -test strategy.rts --data ./daily_bars.parquet --output ./results
```

Installing from source (to change PhotonTest or build the Rust core yourself) is
in the [setup guide](https://github.com/photon-research/photontest/blob/main/SETUP.md).

## Use it from an AI agent (MCP)

[![PhotonTest MCP server](https://glama.ai/mcp/servers/photon-research/photontest/badges/score.svg)](https://glama.ai/mcp/servers/photon-research/photontest)

The MCP server starts with `photontest mcp --profile rts` (in Claude Code:
`claude mcp add photontest -- photontest mcp --profile rts`). That profile has the script tools, which is what most
agents need. Leave it out to get every tool.
It is in the official MCP Registry as `io.github.photon-research/photontest` and on
[Glama](https://glama.ai/mcp/servers/photon-research/photontest), where you can browse its tools and check its
quality score before installing.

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

## Free and paid

- **Free (MIT license):** everything in this repository. Backtesting,
  research, order sheets and commercial use of backtests are all free.
- **PhotonLive Pro** (paid, with a free 30-day trial): paper and live trading
  on your own server with Alpaca and Binance USD-M, and Interactive Brokers
  through PhotonOMS; unattended runs; PhotonOMS for several books on one
  account; and the live screens in PhotonDesk and live tools in the MCP server.
  It is not part of the free package: buyers get a private repository with
  PhotonTest and PhotonLive Pro together, under its own license. Write to
  photonresearchhq@gmail.com for a trial.

## What it covers

- US stocks and ETFs, futures and crypto, on daily and intraday bars.
- Options, FX, bonds and multi-currency portfolios are not covered.
- Runs on Windows 10/11 (x64; ARM PCs run the x64 build), macOS (Apple
  Silicon and Intel) and Linux x86-64; live trading (PhotonLive Pro) runs on a
  Linux server. The prebuilt Rust core needs Python 3.12 or newer. On Python 3.10 or 3.11, PhotonTest installs without it and runs on
  the slower Python engine only; `photontest quickstart` needs the Rust core.
- You bring the market data: your own files, a supported download, or
  [PhotonData](https://github.com/photon-research/photondata) (`pip install photondata`;
  after the one-command install, `uv tool install --upgrade --python 3.12
  "photontest[data,gui,mcp]" --with photon-rust-core --with photondata`).
  See [data sources](https://github.com/photon-research/photontest/blob/main/docs/data/DATA_SOURCES.md).

## Documentation

- [Documentation index](https://github.com/photon-research/photontest/blob/main/docs/CURRENT_DOCUMENT_MAP.md)
- [Quick start with Python](https://github.com/photon-research/photontest/blob/main/docs/guides/QUICK_START.md)
- [Which way should I use?](https://github.com/photon-research/photontest/blob/main/docs/guides/WHICH_WAY.md), with a list of the words we use
- [Examples index](https://github.com/photon-research/photontest/blob/main/examples/README.md)
- [Can I trade my style with this?](https://github.com/photon-research/photontest/blob/main/docs/LIMITATIONS.md) What PhotonTest does well and what it cannot do
- [Supported platforms](https://github.com/photon-research/photontest/blob/main/docs/SUPPORTED_PLATFORMS.md)
- [Weight books](https://github.com/photon-research/photontest/blob/main/docs/guides/WEIGHT_BOOKS.md) for portfolios that say how much to hold
- [Scripts on one page](https://github.com/photon-research/photontest/blob/main/docs/guides/SCRIPTS_ON_ONE_PAGE.md), then the full [RTS language guide](https://github.com/photon-research/photontest/blob/main/docs/RTS_LANGUAGE.md) and [expression reference](https://github.com/photon-research/photontest/blob/main/docs/reference/DSL_REFERENCE.md)
- [Selector-first guide](https://github.com/photon-research/photontest/blob/main/docs/guides/SELECTOR_FIRST_GUIDE.md) for ranking a stock universe before testing entries
- [PhotonDesk](https://github.com/photon-research/photontest/blob/main/photondesk/README.md) and the [AI agent guide](https://github.com/photon-research/photontest/blob/main/docs/agent/README.md)
- [Contributing](https://github.com/photon-research/photontest/blob/main/CONTRIBUTING.md)
- [Legal](https://photonresearch.dev/legal)

Release news and the four free portfolios by email: [photonresearch.dev/photontest#subscribe](https://photonresearch.dev/photontest#subscribe)
