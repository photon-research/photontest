# Which way should I use?

All of these use the same backtest engine. Start with one. You can switch later.

| You want to | Use | Start here |
|---|---|---|
| See a real result first | `photontest quickstart` | [Quick start](QUICK_START.md) |
| Click, edit and look at charts | PhotonDesk, the desktop app (`photondesk`) | [PhotonDesk](../../photondesk/README.md) |
| Know whether your prices can be trusted | `photontest data check FILE` (or a script, or `yahoo:SPY,QQQ`) | [Check the prices first](../data/DATA_SOURCES.md#check-the-prices-first) |
| Test buy and sell rules | A script (`.rts`), run with `photontest -test` | [Scripts on one page](SCRIPTS_ON_ONE_PAGE.md), then the [script language](../RTS_LANGUAGE.md) |
| Ask how a script's result was made | `photontest robust SCRIPT`: nearby settings, its numbers chosen by the past, higher costs, another day of the month, the best trades, the order of the days, the same holdings later, the market, how much money fits | [Questions about one result](IMPORT_REALTEST_SCRIPT.md#questions-about-one-result-photontest-extension) |
| See what happened after a formula was high or a condition was true | `photontest signal SCRIPT` | [Signal report](IMPORT_REALTEST_SCRIPT.md#what-happened-after-a-formula-photontest-extension) |
| Know whether your result is only SPY, bonds or gold in disguise | A few lines of Python over your run's `equity.csv` | [Is my strategy the market in disguise?](MARKET_IN_DISGUISE.md) |
| See what a price does before and after earnings, news or any list of dates | `photontest signal SCRIPT --item NAME` with your dates in an event file | [The days around an event](IMPORT_REALTEST_SCRIPT.md#the-days-around-earnings-news-or-any-dated-event-photontest-extension) |
| Bring a RealTest script | `photontest rt-audit`, then run it as a script | [Import guide](IMPORT_REALTEST_SCRIPT.md) |
| Know since when RealTest's or your broker's trades differ from your run | `photontest import-trades FILE --against SCRIPT`, or `pt.compare_trades` | [Compare the trades](COMPARE_WITH_NATIVE_REALTEST.md#4-compare-the-trades) |
| Let an AI agent do the work | The MCP server with the script tools | [Agent guide](../agent/AGENTS.md) |
| Run many tests from your own code | Python: `pt.run_rts` for scripts, `pt.run_backtest` for strategies written in Python | [Quick start, Python part](QUICK_START.md#5-write-a-backtest-in-python) |
| Have the report page of a Python run | `pt.write_report(result, "results", data=data)` | [Reading the results](QUICK_START.md#6-reading-the-results) |
| Write entries and exits as Python code, bar by bar | A Python strategy. It runs on the Python engine | [Python strategies](../../examples/python_strategies/README.md) |
| Use your own indicator or a machine learning forecast | A `Column` or `Learn` item in a script | [Columns and Learn](COLUMNS_AND_LEARN.md) |
| Run several strategies in one account | One script with several strategies | [Portfolio books](PORTFOLIO_BOOKS.md) |
| Know how much money to give each of your finished runs | A few lines of Python over their `equity.csv` | [How much of each finished run?](PORTFOLIO_BOOKS.md#how-much-of-each-finished-run) |
| Say how much to hold instead of when to trade | Weights: `pt.backtest_weights` for a table you already have, or a weight book | [Weight books](WEIGHT_BOOKS.md) |
| Get tomorrow's orders to place by hand | `photontest evening` each evening; `photontest -orders` for one sheet of the simulated account | [The evening run](EVENING_RUN.md) |
| Have the orders placed for you | PhotonLive Pro, a paid add-on with a free trial: `photontest-live trade SCRIPT` starts a tested script on a paper account | [README](../../README.md#free-and-paid) |

**Not sure?** Run the quick start, open the sample book in PhotonDesk, change one rule and run it again.

**If you already have a table of target weights**, this is the shortest way to test it:

```python
import photontest as pt

result = pt.backtest_weights(weights, prices, costs=5)   # costs: 5 basis points per side
print(pt.calculate_metrics(result)["Sharpe"])
```

`weights` has one row per date and one column per symbol; 0.25 means 25% of the account. `prices` is a table of closing
prices with the same layout, or PhotonTest price bars. The weights of one day are traded at the next bar's open. With closing
prices only, that is the next close.

Ready examples for each way are in the [examples index](../../examples/README.md).

## Words we use

| Word | Meaning |
|---|---|
| Bar | One row of prices for one symbol: open, high, low, close and volume of a day, an hour or a minute |
| Script | A text file ending in `.rts` with your data, settings and strategies |
| Strategy | One set of rules: what to buy or sell, when, and how much |
| Book | All strategies that share one account |
| Sleeve | One strategy inside a book |
| Setup | The condition that must be true before a strategy may enter |
| Order sheet | The list of orders a book wants for the next session |
| Weight | The share of the account to hold in a symbol. 0.25 is 25%, and a minus sign means short |
| Target strategy | A strategy that trades toward a wanted position instead of using entry and exit rules |
| Weight book | A book built from functions that return weights |
| Node | One named part of a weight book. Nodes add up to the final weights |
| Column | An extra value per bar, such as your own indicator, that a script can read by name |
| Universe | The list of symbols a strategy may trade |
| Slippage | The gap between the price you expected and the price you got |
| Drawdown | The fall from the highest account value so far |
| Sharpe | Return compared with how much it swings. Higher is better |
| Look-ahead | Using a value before it was known. It makes a backtest look better than it can be |
| Holdout | Recent data you put aside and look at once, at the end |
| Walk-forward | Choosing settings on old data and testing them on the data that comes next, again and again |
| Rust core, Python engine | The fast engine PhotonTest uses by default, and the slower one behind it for the few things the fast one cannot run |
