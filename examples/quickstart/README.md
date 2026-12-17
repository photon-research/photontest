# Classic ETF Portfolio in Python

Six parts share one $100,000 account. Each part uses a share of the account's
value when it trades. All six wait for 252 prior trading sessions.

| Part | Share | Rule |
| --- | ---: | --- |
| Rotation | 40% | At month-end, rank SPY, QQQ, EFA, EEM, TLT, IEF, GLD and DBC by their average return over 21, 63, 126 and 252 sessions. At the next open, put one third of this part in each of the top three funds with a positive score. Put any empty slots in SHY. |
| SPY or TLT | 10% | At month-end, pick the fund with the higher 63-session return. SPY wins ties. Trade at the next open. |
| Bond and gold trend | 15% | Give TLT and GLD 7.5% each while their close is above their own 200-session average. Check each close and trade at the next open. |
| QQQ dip | 20% | Buy at the close when QQQ is more than three average daily ranges below its 10-session high. Use 25 sessions for the average range. Sell at the first close above the prior day's high or after 10 sessions, whichever comes first. |
| Weak close | 20% | Buy SPY or QQQ when it closes in the bottom fifth of its daily range. Buy at that close with 10% per fund and sell at the next close. |
| TLT month-end | 20% | Buy TLT at the close with five NYSE sessions left in the month. Sell at the month's last close. |

When holdings need more cash than the account has, it borrows at 5% a year.
Each buy and sell moves the fill price 0.01% against the trade. There is no
commission. The three short-term rules assume a fill at the close that
sets the signal. In practice, a closing order must be sent before the bell.

## Run the comparison

From the PhotonTest checkout, in its Python environment, run these commands.

```bash
photontest quickstart --no-open
python -m examples.quickstart.classic_etf_portfolio
```

The first command downloads prices from Yahoo Finance if needed. If you
already have a Parquet file with daily prices for all nine funds, use it
with `--data PATH` on the Python command and skip the first command. Add
`--leverage 1.5` to make every part 1.5 times as large in both versions.

## Example results

These runs used Yahoo Finance prices from 2006-02-06 to 2026-12-14. Both
first traded on 2007-02-08 and used the prior close as the starting value.

| Version | Annual return | Sharpe | Worst drop | Average gross | Peak gross |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 11.02% | 1.19 | 11.56% | 0.71x | 1.29x |
| RTS | 11.02% | 1.19 | 11.56% | 0.71x | 1.29x |

Sharpe compares daily returns with how much they vary. It uses a zero
risk-free rate and 252 sessions per year. Worst drop is the largest fall
from an earlier account high. Gross is the value of all holdings divided
by the account's value after debt. At 1.29x, the book holds $129 for every
$100 in the account.

Python works out the two monthly picks and their weights from the price
table. The [RTS book](../../photontest/quickstart/classic_etf_portfolio.rts)
works them out inside the script. Both sell and rebuild those parts at
each rebalance. The results match to the precision shown above.

Both runs used the Rust core. Yahoo Finance can revise past prices and add
new sessions, so your numbers may differ a little.

Past results, not a recommendation.
