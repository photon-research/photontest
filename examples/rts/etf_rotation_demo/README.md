# Monthly ETF rotation and a QQQ dip trade

This demo tests two ideas in one $100,000 account. It also runs each idea on its
own and compares them with buying and holding SPY.

- **Monthly rotation.** On the last trading day of each month, average each
  fund's returns over 21, 63, 126 and 252 sessions. Rank SPY, QQQ, EFA, EEM, TLT,
  IEF, GLD and DBC. Put a third of the account in each of the top three. Any slot
  with a score at or below zero goes to BIL, a Treasury-bill ETF. Sell and
  rebuild the sleeve at the next open, even if a fund stays in the top three.
  The idea is to favor recent winners while avoiding funds with negative
  momentum. [Ranking past winners](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x) ·
  [Following positive trends](https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing)
- **QQQ dip.** Buy if QQQ closes more than three average daily ranges below
  its 10-day high. Use the last 25 days to measure the average range. Sell
  when QQQ closes above the previous day's high or after 10 sessions. This
  is a short-term rebound trade in an index ETF, the family Connors and Alvarez
  describe in *Short Term Trading Strategies That Work* (2008). Its buy and sell fills use that day's close
  (`ThisClose`). That assumes a near-close signal can be used to send a
  market-on-close order and get the modeled closing price.
  [Research on short-term reversals](https://doi.org/10.1093/rfs/hhs066)
- **Costs and borrowing.** Pay half a cent per share ($1 minimum per order)
  and 2 basis points (0.02%) of price on each buy and sell. With the dip trade
  sized at 100% of equity, the two sleeves target
  about 200% in holdings when both are fully invested. Actual exposure moves
  with prices. PhotonTest charges interest on borrowed cash using the latest
  prior-day 3-month Treasury yield plus 1 percentage point per year.
  [FRED Treasury yield](https://fred.stlouisfed.org/series/DGS3MO)

PhotonTest's first-run book, the Classic ETF Portfolio (`photontest quickstart`), uses this rotation (with SHY
instead of BIL as the reserve) and this dip trade as two of its six parts.

## Run it

Follow the [source install](../../../README.md#quick-start) to set up PhotonTest
and check the install. With your virtual environment active, run these commands
from the checkout root.

```bash
python -m pip install -e ".[data,research,plot]"
photontest doctor
photontest reference check
cd examples/rts/etf_rotation_demo
python run_demo.py
python check_rotation.py
```

The first run downloads prices from Yahoo Finance and Treasury rates from FRED.
Later runs reuse the local file.
The runner prints the table and saves each run's trade list and daily account
value under `results/`. After the run, open the generated chart at
`results/equity.png`.

## Results from 2026-12-14

Yahoo Finance supplied dividend-adjusted daily ETF prices from 2007-05-30 to
2026-12-11. The full test starts on 2008-05-29 after 252 warm-up sessions. FRED
rates run through 2026-12-10, the preceding session. All six backtests used the
Rust core on PhotonTest 0.10.2, commit `2efa7c241f`. Two runs with no data
file took 27.2 and 54.8 seconds for the backtests and 44.2 and 74.1 seconds
including the download and chart. The table shows the second run.
[Yahoo download method](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)

Each cell shows annual return / Sharpe / biggest peak-to-trough drop / closed
trades per year. Sharpe uses daily returns and a zero comparison rate. The
shorter windows use the same running accounts, including positions already
open. Once the test ends, remaining holdings sell at the last close with costs.
The timing check moves each rule-based fill one session later, keeping rotation
at the open and dip at the close.

| Variant | Full | 2018+ | 2025+ |
| --- | --- | --- | --- |
| Rotation | 9.94% / 0.78 / 20.89% / 35.6 | 12.73% / 0.94 / 15.38% / 35.5 | 13.32% / 0.84 / 15.38% / 38.1 |
| Dip alone | 8.63% / 0.69 / 19.51% / 11.5 | 8.42% / 0.63 / 15.08% / 12.0 | 9.59% / 0.66 / 14.70% / 11.8 |
| Rotation + dip | 18.62% / 0.90 / 31.05% / 47.1 | 21.10% / 0.94 / 27.43% / 47.5 | 22.87% / 0.86 / 27.43% / 49.9 |
| Rotation + dip, 2x costs | 17.16% / 0.84 / 31.35% / 47.1 | 19.72% / 0.89 / 27.59% / 47.5 | 21.51% / 0.82 / 27.59% / 49.9 |
| Rotation + dip, 1 bar later | 13.69% / 0.70 / 35.10% / 47.1 | 13.85% / 0.67 / 26.70% / 47.5 | 16.05% / 0.66 / 25.13% / 49.9 |
| SPY buy and hold | 11.11% / 0.63 / 50.69% / 0.1 | 13.13% / 0.74 / 33.72% / 0.1 | 11.09% / 0.68 / 18.75% / 0.5 |

On May 30, 2008, the top scores were DBC 29.46%, GLD 8.79% and EEM 7.77%.
The trade list shows all three bought at the June 2 open. The pandas check
matched 223 month-ends, including October 2008 when BIL took a slot.

Data file SHA-256:
`05aa3939f973eaade7b3830d2227adb5e4152b305fb79f558def0acc925d404f`

## What can change these results

- We chose this dip rule while trying to match a chart from a public X post. The
  post's author did not supply the rule. Expect weaker
  results on fresh data. These overlapping time windows are historical views
  of the same test.
- The combined annual return fell from 18.62% to 13.69% when fills moved one
  session later. A live near-close signal can differ from the final daily bar.
- Yahoo can revise its bars and dividend adjustments. Share counts and
  commissions are in adjusted-price units, so old per-order costs are
  estimates. The backtest does not model broker margin calls or taxes.
- This is a learning example. It is not investment advice.
