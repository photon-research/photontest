# Sample books

[Starter Book](starter.rts) combines a monthly trend rule across five ETFs with a QQQ dip-buying rule. [Core-satellite](core_satellite.rts) shows a monthly book with three parts and free data for every symbol. [Complete Demo](complete_demo.rts) joins an SPY trend rule and a monthly ETF rotation in one account, with ranking, target weights, volatility sizing and rebalancing.

## Run

Activate an environment with the PhotonTest `data` and `research` extras, then run `photontest doctor` and `photontest reference check`. From this folder, run one backtest at a time.

```bash
python fetch_data.py --book starter --output data
photontest -check starter.rts --bind starter.parquet=data/starter.parquet
photontest -test starter.rts --bind starter.parquet=data/starter.parquet --core rust_only --output runs/starter

photontest -check core_satellite.rts
photontest -test core_satellite.rts --core rust_only --output runs/core_satellite

photontest -check complete_demo.rts
photontest -test complete_demo.rts --core rust_only --output runs/complete_demo
```

Core-satellite and the Complete Demo download their own free Yahoo prices on the first run. The Starter Book needs a prepared column, so `fetch_data.py` makes its file.

The Complete Demo's Python version reads a file too. Make it with `python fetch_data.py --book complete_demo --output data`, then run from the checkout root: `python examples/strategy_library/showcase/complete_demo_portfolio.py examples/rts/books/data/complete_demo.parquet`.

Check for `core: rust` in each run. Add `--through YYYY-MM-DD` to the download to set a last session. Yahoo can revise past adjusted bars. See the [Yahoo download parameters](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html).

### Starter Book

- **Global trend.** At the last NYSE close of each month, compare each of five ETFs with its last ten month-end closes. Target 8% of the account above the average, or 0% otherwise. Fill at the next open. The fetch script prepares the target column from completed closes. [Faber’s monthly rule](https://mebfaber.com/2017/12/13/episode-86-quantitative-approach-tactical-asset-allocation/)
- **QQQ dip.** Use 30% of the account when QQQ closes in the bottom fifth of its own daily range. Sell when it closes above the prior day's high. Both fill at the signal close. The exit rule is the [Python sample’s](../../strategy_library/single_asset/ibs_mean_reversion.py). [Pagonidis’s study](https://www.naaim.org/wp-content/uploads/2014/04/00V_Alexander_Pagonidis_The-IBS-Effect-Mean-Reversion-in-Equity-ETFs-1.pdf)

Each fill uses 0.01% adverse slippage and zero commission. The RTS test closes holdings on the final day. The QQQ rule uses final closing prices for its signals and fills. An order sent before the close may see a different signal.

### Core-satellite

- **SPY core.** Compare SPY's last monthly close with its 200-day average and target a 60% entry if it qualifies. Refresh the position at the next open.
- **Sector momentum.** On the same close, rank six sectors above their 200-day average. The score is 70% of the 126-day return plus 30% of the 63-day return. Size the winner between 8% and 25% using that day's trading range. Rebuild at the next open each month and exit sooner at the next open after a close below the average.
- **IEF defense.** Enter at the next open after month-end and refresh monthly. The 75% target uses the Python code’s same-symbol shares check. It looks for SPY-strategy holdings in IEF, so IEF can be held alongside SPY.

Each fill uses 0.01% adverse slippage and zero commission. The sample uses a range-based size for the sector position. `AccountType: Cash` keeps it from borrowing. See the [Python book](../../strategy_library/showcase/core_satellite_vol_target.py) and the [comparison notes](gaps.md).

### A Small Book for a Paper Account

[This script](paper_book.rts) is a small one to try on a paper account, not a result to judge. One part holds the two strongest of four broad ETFs above their 200-day average and checks once a week; the other buys a short dip in SPY. It sets `AccountType: Cash` and `Calendar: NYSE`, which live needs. See "Trade an `.rts` script on paper" in the [live guide](../../../photontest_live/README.md).

### Complete Demo

This book grows out of the two RTS demos below. It keeps their trend and rotation ideas, leaves out their dip trades, and adds what a full book uses: three sleeves in one cash account, ranking, target weights, volatility sizing and rebalancing. Every signal reads a close. Every fill is at the next open.

- **SPY trend, up to 40%.** Count how many of SPY's 50-, 100- and 200-day averages the close is above, as Demo Long does. Target 40% times that share, times `Min(1, 15 / HVOL(20))`. The weight shrinks when SPY's 20-day volatility is above 15% a year. The target is checked every session, and the difference trades at the next open. [Faber's trend rule](https://mebfaber.com/white-papers/) · [Volatility-managed portfolios](https://doi.org/10.1111/jofi.12513)
- **ETF rotation, 60%.** At the last NYSE close of each month, score SPY, QQQ, EFA, EEM, TLT, IEF, GLD, DBC and BIL by the average of their 1-, 3-, 6- and 12-month returns, the ETF rotation demo's score. Buy each ETF that ranks in the top three with a score above zero. Unlike that demo, BIL is ranked too and can take a slot; that changed the holdings at 2 of 223 month-ends. A slot gets 20% times `Min(1, 10 / HVOL(20))`, so a calm fund gets the full 20% and a wild one less. Sell and rebuild every slot at the next month-end. [Ranking past winners](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x) · [Time-series momentum](https://doi.org/10.1016/j.jfineco.2011.11.003)
- **BIL reserve.** At the same month-end, BIL gets what the slots leave of the 60%: empty slots, a slot BIL wins itself, and the part of each slot cut by the volatility cap.

Each fill pays 0.01% adverse slippage and zero commission. Holdings are whole shares. The Python account never borrows. The RTS twin can hold slightly more than its cash on a rebalance day, at most 0.6% of the account, with no interest charged. Cash outside BIL earns nothing. The test sells all holdings on the final day. Each fund needs 252 prior sessions, so trading starts on 2008-05-30. The weights and volatility targets were picked from a small grid of round numbers. [Python book](../../strategy_library/showcase/complete_demo_portfolio.py)

We compared 20 variants on the full history and on 2008–2017: sleeve weights of 40/60, 50/50 and 30/50/20, volatility targets of 10% and 15%, and volatility sizing on and off. The chosen book had the best Sharpe on 2008–2017 and the second best on the full history, which includes 2018 onward. No window was held out, so treat the later columns as part of the same test. A 3-ATR trailing stop cut the rotation's Sharpe from 0.78 to 0.64. A turn-of-the-month SPY trade added trades but no Sharpe. The book uses neither.

The Python and RTS versions end $45 apart on $404,870 of final equity. 2,405 of 2,442 Python trades match an RTS trade on dates and prices, and 2,271 of those also match on shares. The rest differ by 1 to 3 shares in the trend sleeve, 1 share in the rotation, or up to 10 BIL shares when cash is short, and the unmatched trades are trend lots of 1 or 2 shares. These are small differences.

### Demo Long

The existing RTS demo trades the SPY/QQQ RSI(2) dip, three SPY moving-average rules and three layers of ETF momentum rank at the same close that generates the signal. Its SPY overnight dip buys the signal close and sells at the following open. Both dip rules are textbook index trades in the style of Connors and Alvarez, *Short Term Trading Strategies That Work* (2008). The script charges zero commission and zero slippage and uses the importer’s default price rounding. [Demo script](../demo/demo_long.rts)

### ETF rotation and QQQ dip

The existing RTS demo rotates into positive ETF momentum or Treasury bills at the next open after month-end. The QQQ dip buys the signal close and sells on a rebound or after ten bars, at that close, a short-term index rebound trade in the style of Connors and Alvarez (2008). The book pays 0.02% slippage per fill, $0.005 per share with a $1 minimum, and the previous 3-month Treasury yield plus 1 percentage point on borrowed cash. Its original write-up includes doubled costs and a one-session fill delay. [Rotation demo](../etf_rotation_demo/README.md)

## Measured history

Starter Book, Demo Long and ETF rotation use their RTS scripts. Core-satellite and Complete Demo use their Python library rules. SPY is the dividend-adjusted buy-and-hold comparison over each book’s own dates, with no trading cost or closing sale. The Complete Demo also shows a 60/40 SPY/IEF mix, rebalanced at each month-end close with no cost, and its own result at 3 bp (0.03%) per side. The shorter windows use the running account, including positions already held. The ETF rotation and Complete Demo windows start after their 252-session warm-up, so their 2008–2017 column starts on 2008-05-29.

Each cell is **annual return / Sharpe / biggest drawdown / closed trades per year / average gross exposure**. Sharpe uses daily returns and a zero comparison rate. Gross exposure is average daily market value of holdings divided by account value. Starter and the Complete Demo count closed ETF rebalance lots along with ordinary closed trades.

| Book or benchmark | Full | 2008–2017 | 2018 onward | 2025 onward |
| --- | --- | --- | --- | --- |
| Starter Book | 6.18% / 0.93 / 11.16% / 64.1 / 37.4% | 5.61% / 0.82 / 11.16% / 64.8 / 37.8% | 6.99% / 1.03 / 9.76% / 67.4 / 37.9% | 5.47% / 0.79 / 8.08% / 72.2 / 41.9% |
| SPY (Starter Book) | 10.51% / 0.62 / 55.19% / 0.0 / 100.0% | 8.45% / 0.50 / 52.30% / 0.0 / 100.0% | 12.98% / 0.74 / 33.72% / 0.0 / 100.0% | 10.41% / 0.65 / 18.76% / 0.0 / 100.0% |
| Core-satellite | 7.56% / 0.72 / 29.70% / 32.1 / 97.3% | 9.34% / 0.94 / 13.02% / 31.4 / 96.3% | 5.00% / 0.46 / 29.70% / 32.7 / 98.2% | -0.66% / 0.01 / 11.39% / 35.5 / 97.8% |
| SPY (Core-satellite) | 10.75% / 0.64 / 55.19% / 0.0 / 100.0% | 8.45% / 0.50 / 52.30% / 0.0 / 100.0% | 13.14% / 0.74 / 33.72% / 0.0 / 100.0% | 11.10% / 0.68 / 18.76% / 0.0 / 100.0% |
| Complete Demo | 7.84% / 0.92 / 12.04% / 131.7 / 88.7% | 6.74% / 0.83 / 12.04% / 138.5 / 88.5% | 9.02% / 1.01 / 9.93% / 124.5 / 88.8% | 9.32% / 1.02 / 9.50% / 118.8 / 90.5% |
| Complete Demo, 3 bp per side | 7.44% / 0.88 / 12.48% / 129.6 / 88.7% | 6.35% / 0.79 / 12.48% / 136.6 / 88.5% | 8.63% / 0.97 / 9.96% / 122.0 / 88.8% | 8.92% / 0.98 / 9.55% / 115.7 / 90.5% |
| SPY (Complete Demo) | 11.14% / 0.63 / 50.70% / 0.0 / 100.0% | 9.32% / 0.54 / 50.70% / 0.0 / 100.0% | 13.14% / 0.74 / 33.72% / 0.0 / 100.0% | 11.10% / 0.68 / 18.76% / 0.0 / 100.0% |
| 60/40 SPY/IEF (Complete Demo) | 8.10% / 0.76 / 30.85% / 0.0 / 100.0% | 7.79% / 0.74 / 30.85% / 0.0 / 100.0% | 8.44% / 0.77 / 21.28% / 0.0 / 100.0% | 8.23% / 0.79 / 10.56% / 0.0 / 100.0% |
| Demo Long | 8.85% / 1.03 / 13.84% / 205.8 / 64.0% | 8.44% / 1.03 / 12.45% / 208.7 / 64.6% | 10.44% / 1.08 / 13.84% / 207.4 / 66.1% | 13.84% / 1.26 / 8.32% / 224.3 / 68.5% |
| SPY (Demo Long) | 10.40% / 0.62 / 55.19% / 0.0 / 100.0% | 8.45% / 0.50 / 52.30% / 0.0 / 100.0% | 13.14% / 0.74 / 33.72% / 0.0 / 100.0% | 11.10% / 0.68 / 18.76% / 0.0 / 100.0% |
| ETF rotation + dip | 18.62% / 0.90 / 31.05% / 47.1 / 116.5% | 16.36% / 0.87 / 31.05% / 46.7 / 116.2% | 21.10% / 0.94 / 27.43% / 47.5 / 116.8% | 22.87% / 0.86 / 27.43% / 49.9 / 116.3% |
| SPY (ETF rotation + dip) | 11.14% / 0.63 / 50.70% / 0.0 / 100.0% | 9.32% / 0.54 / 50.70% / 0.0 / 100.0% | 13.14% / 0.74 / 33.72% / 0.0 / 100.0% | 11.10% / 0.68 / 18.76% / 0.0 / 100.0% |

Starter ends December 14, 2026, the last complete Yahoo session of its run. The four other books end December 11, 2026.

The ETF and Complete Demo prices use Yahoo adjusted closes to adjust all four daily price fields. These are historical examples with fixed rules. The four windows overlap and no window was held out for validation.

Local runs produce the equity charts and CSVs. The table below lists the first session for each historical example.

| Book | Test starts |
| --- | --- |
| Starter Book | 2006-02-06 (first trade 2006-02-09, last session 2026-12-14) |
| Core-satellite | 2002-07-30 |
| Complete Demo | 2008-05-29 |
| Demo Long | 2004-11-18 |
| ETF rotation + dip | 2008-05-29 |

[Differences and small reproductions](gaps.md)

## Run times

All runs used Rust. Starter Book ran on PhotonTest `c2aa8446a7`, and the Complete Demo on PhotonTest `710247aae` with its Rust core rebuilt from that commit; the other runs used `b63345b01`. Starter, Core-satellite and Complete Demo passed `-check`. The table shows wall time with one Rust thread. Python times cover the backtest call and RTS times cover the CLI start and exported results.

Starter Book used `starter.parquet` (SHA-256 `fea54c5b051b921bc4ca0685b96b2837644d209abcfbd3912cd63f558d0d5903`).

| Run | Seconds |
| --- | ---: |
| Starter Book, RTS | 2.62 |
| Core-satellite, Python | 0.40 |
| Core-satellite, RTS | 2.59 |
| Complete Demo, Python | 2.32 |
| Complete Demo, RTS | 4.27 |
| Demo Long, RTS | 2.67 |
| ETF rotation + dip, RTS | 4.12 |

Starter and Core-satellite have the two new RTS versions. The existing rotation demo was rerun once for the missing 2008–2017 row, gross exposure, sleeve P&L and chart. Its published base annual return, Sharpe and drawdown agree at the shown precision. The Complete Demo replaced a four-stock version that lost 5.65% a year. Its new Python and RTS versions were written together.
