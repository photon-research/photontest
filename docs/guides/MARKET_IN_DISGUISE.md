# Is my strategy the market in disguise?

A strategy can trade every week and still earn what a fixed mix of SPY and bonds earns. Ask your account curve: which mix of a few
ETFs, held all the time, moves the way I do, and what do I earn on top of it?

## First, a case with a known answer

A made-up strategy that is half SPY and half TLT and nothing else, on made-up prices:

```python
import numpy as np
import pandas as pd
import photontest as pt

rng, days = np.random.default_rng(3), pd.bdate_range("2015-01-01", "2024-12-31", name="date")
daily = pd.DataFrame(rng.normal([0.0004, 0.0001, 0.0003], [0.011, 0.009, 0.010], (len(days), 3)), index=days, columns=["SPY", "TLT", "GLD"])
prices = 100 * (1 + daily).cumprod()
halves = pd.DataFrame({"SPY": 0.5, "TLT": 0.5}, index=days[::21])  # set back to half and half every 21 days
pt.write_report(pt.backtest_weights(halves, prices), "disguise")
```

Then the question, in a few lines:

```python
mine = pd.read_csv("disguise/equity.csv", index_col="time", parse_dates=True)["equity"].rename("mine")
moves = pd.concat([mine, prices], axis=1).dropna().pct_change().dropna()  # daily moves, on the days both have
moves = moves[moves["mine"].ne(0).cummax()]                               # from the first day with a position


def mix(moves):
    held = np.c_[np.ones(len(moves)), moves.drop(columns="mine")]
    sizes = np.linalg.lstsq(held, moves["mine"], rcond=None)[0]
    rest = moves["mine"] - held @ sizes
    error = (rest.var() * np.linalg.inv(held.T @ held)[0, 0]) ** 0.5
    return pd.Series([*sizes[1:], 252 * sizes[0], 252 * error, 1 - rest.var() / moves["mine"].var()],
                     [*moves.columns.drop("mine"), "left a year", "error", "explained"])


years = {year: mix(part) for year, part in moves.groupby(moves.index.year)}
print(pd.DataFrame({"all years": mix(moves), **years}).T.round(3).head(4))
```

```text
             SPY    TLT    GLD  left a year  error  explained
all years  0.500  0.499 -0.000       -0.000  0.001      0.999
2015       0.497  0.501 -0.000        0.000  0.002      1.000
2016       0.500  0.501 -0.000       -0.000  0.002      1.000
2017       0.500  0.499  0.001       -0.003  0.002      1.000
```

It finds the disguise: half SPY, half TLT, no gold, and nothing left.

- **SPY, TLT, GLD:** the size of each in the mix. 0.5 is half of your account.
- **left a year:** what you earned beside that mix, 0.023 is 2.3% a year.
- **error:** how far that number moves by chance alone. Less than twice its error is not proven.
- **explained:** the share of your daily ups and downs that the mix makes too. Near 1, you are the mix.

## Then your own run and real ETFs

`photontest -test my.rts --output my_run` writes `my_run/equity.csv`, and `pt.write_report` does it for a Python run. Read that file
in place of `disguise/equity.csv` and take real prices:

```python
prices = pt.load_yfinance_multiple(["SPY", "TLT", "GLD"], start="2005-01-01")["C"].unstack("symbol")
```

This is a script that holds the strongest two of TLT, GLD and IEF while they are above their 200-day average, 2006 to 2026:

```text
             SPY    TLT    GLD  left a year  error  explained
all years -0.055  0.276  0.248        0.023  0.014      0.531
2008      -0.011  0.674  0.041       -0.015  0.043      0.883
2019      -0.014  0.636  0.031        0.009  0.007      0.993
2025      -0.026  0.153  0.602        0.001  0.014      0.987
```

- **It holds no SPY,** so against SPY alone it looks like something new. With bonds and gold in the mix half of it is explained, and
  in a typical year 80%.
- **2.3% a year with an error of 1.4% is not proven.** Less than twice the error can be chance.
- **Now the years.** 2.3% looks like skill, but with a new mix for each year -1.7% a year is left on average. The 2.3% came from moving
  between bonds and gold over the years: 0.67 in bonds in 2008, 0.60 in gold in 2025. That move is the bet you make with this strategy.

## Five things that spoil the answer

- **Few days:** the error tells you. With 60 days it is about 4% a year, and nothing can be seen.
- **ETFs that move together:** take one of each kind, SPY or QQQ, TLT or IEF, or the sizes jump between the two.
- **Different trading days:** the lines above measure from one shared day to the next, so a holiday on one side loses nothing.
- **Prices without dividends:** use adjusted prices, as Yahoo's are here. Without dividends a plain 60/40 mix seems to earn 3% a year
  on top of itself.
- **Sizes that change:** one mix for all years describes a strategy that moves around badly. Always look at the years.

For SPY alone, `photontest robust SCRIPT` has the answer under "Market exposure"; `--benchmark TLT` asks it about another symbol of
your data.
