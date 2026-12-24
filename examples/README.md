# PhotonTest examples

Start with the [install and quick start](../docs/guides/QUICK_START.md). Run the
examples from the source checkout unless the example says it also works from an installed wheel.

Start here: `photontest quickstart` downloads free daily ETF prices and runs the **Classic ETF Portfolio**, the
first-run book PhotonTest shows everywhere: five textbook rules in one account. Its script is
[`photontest/quickstart/classic_etf_portfolio.rts`](../photontest/quickstart/classic_etf_portfolio.rts) and its
Python version is [`quickstart/classic_etf_portfolio.py`](quickstart/README.md). More sample books, with their
charts and numbers, are in [`rts/books`](rts/books/README.md).

| Example | Data you need |
|---|---|
| First-run book, `photontest quickstart` | Downloads daily Yahoo Finance prices for nine ETFs (no key). `--offline` uses made-up prices. Also works from an installed wheel. |
| [Classic ETF Portfolio in Python](quickstart/README.md) | The prices `photontest quickstart` saved. |
| [Quick start in your browser](notebooks/photontest_quickstart.ipynb) (Google Colab) | Downloads daily Yahoo Finance prices for nine ETFs (no key). Installs PhotonTest from PyPI. |
| [Find the look-ahead](notebooks/look_ahead.ipynb) (a lesson, about a minute) | Random prices made in the notebook. No download, no key |
| Offline tour, `photontest-example research-journey` | Generates daily and intraday prices. Also works from an installed wheel. |
| [Intraday clocks and sessions](intraday_mtf/README.md) | Generate their own bars, including the examples that write temporary CSV files. |
| [Python strategy callbacks](python_strategies/README.md) | The first example generates prices. Supply your own bars for the other strategy modules. |
| [Yahoo Finance Python example](yfinance_example.py) | Downloads bars from Yahoo Finance. Install the `data` extra. |
| [PTS portfolio files](dsl_strategies/pts/README.md) | Varies by file. See the table for generated data, Yahoo Finance and portfolios that need a data source you provide. |
| [Strategy library](strategy_library/README.md) | Varies by recipe. Many download Yahoo Finance bars. Some generate data or need files you prepare. |
| [DSL strategies](dsl_strategies/README.md) | Supply bars for the strategy's symbols and timeframe. |
| [Multi-strategy starter portfolio](starter_portfolio/README.md) | Supply your own adjusted daily bars. The optional stock strategy also needs historical index membership. |

The [ETF rotation demo](rts/etf_rotation_demo/README.md) README shows how
to run it. It downloads prices from Yahoo Finance and Treasury bill rates from FRED.

To run your own RTS script against a CSV or Parquet file, follow the
[RealTest import guide](../docs/guides/IMPORT_REALTEST_SCRIPT.md).
