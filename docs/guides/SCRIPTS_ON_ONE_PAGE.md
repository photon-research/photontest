# Scripts on one page

A script is a text file ending in `.rts`. It says which prices to read, what to compute, when to buy and sell, and how much.
This page is enough for a first one. The [script language guide](../RTS_LANGUAGE.md) has the rest.

## A complete script

Save this as `dip.rts`. It buys an ETF that closed lower two days in a row while above its 200-day average, and sells it after
a small rise or five days. The prices are free, from Yahoo Finance.

```rts
Import:
    DataSource: Yahoo
    IncludeList: SPY, QQQ, IWM
    StartDate: 2005-01-01

Settings:
    BarSize: Daily
    AccountSize: 100000
    AccountType: Cash                  // never borrow

Data:
    Trend: MA(C, 200)                  // your own name for a formula

Strategy: Dip
    Side: Long
    EntrySetup: C > Trend and C < C[1] and C[1] < C[2]
    ExitRule: C > MA(C, 5) or BarsHeld >= 5
    QtyType: Percent
    Quantity: 30                       // 30% of the account in each
    MaxPositions: 3
    Slippage: 0.0002 * FillPrice       // 0.02% worse than the price, on each fill

Benchmark: SPY                         // the comparison; it uses no money of the account
    Side: Long
    EntrySetup: Symbol = $SPY
    ExitRule: 0
    QtyType: Percent
    Quantity: 100
```

Three more that work as they are: ["Start your own from a short script"](QUICK_START.md#start-your-own-from-a-short-script).

```bash
photontest -check dip.rts                      # finds mistakes, with the line; reads no prices
photontest -check dip.rts --live               # can live read it? What is in the way, and what to write instead
photontest -test dip.rts --output dip_result   # runs it and writes dip_result/report.html
photontest -orders dip.rts                     # the orders for the next open, to place by hand
```

## The sections

| Section | What goes in it | Needed? |
|---|---|---|
| `Import:` | Where the prices come from: Yahoo symbols as above, or your own CSV file | Yes, unless you give `--data` |
| `Settings:` | Account size, dates, bar size | You should |
| `Data:` | Your own names for formulas | No |
| `Parameters:` | Numbers you want to try other values of | No |
| `Strategy: Name` | One set of rules. Write several, and they share the account | Yes |
| `Benchmark: Name` | A strategy to compare with | No |

A section starts at the left edge. Its items are indented, one `Name: value` a line. `//` starts a comment. Capital letters do
not matter.

**Your own prices.** `CSVFields` names the columns in their order.

```rts
Import:
    CSVFile: prices.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
```

**Try other values.** Put `HoldDays` in the rule (`BarsHeld >= HoldDays`) and run `photontest -optimize dip.rts`. `def` is the value a
normal test uses.

```rts
Parameters:
    HoldDays: 3, 5, 7, 9 def 5
```

## The twenty words used most

`[1]` after a word means one bar earlier: `C[1]` is yesterday's close on daily bars.

| Word | Meaning | Example |
|---|---|---|
| `O`, `H`, `L`, `C`, `V` | The bar's open, high, low, close and volume | `C > O and V > V[1]` |
| `and`, `or`, `not` | Join conditions. Put brackets after `not` | `C > O or not (H > H[1])` |
| `MA(x, n)` | Average of the last n bars | `C > MA(C, 50)` |
| `ROC(x, n)` | Change over n bars, in percent | `ROC(C, 20) > 5` |
| `RSI(x, n)` | 0 to 100. Low after falls, high after rises | `RSI(C, 2) < 10` |
| `ATR(n)` | How far the price moves in a normal bar, in dollars | `H - L > 2 * ATR(20)` |
| `Highest(x, n)`, `Lowest(x, n)` | Highest or lowest value of the last n bars, this one included | `C = Highest(C, 20)` |
| `If(test, a, b)` | a when the test is true, else b | `C > If(V > V[1], O, H[1])` |
| `Symbol` | The symbol. Write a name with `$` | `Symbol = $SPY` |
| `#Rank x` | Place among all symbols on this bar. 1 is the highest | `#Rank ROC(C, 60) <= 2` |
| `Shares` | What this strategy holds of the symbol now | `Shares = 0` |
| `BarsHeld` | Bars since the buy, for exits | `BarsHeld >= 10` |
| `FillPrice` | The price you bought at, for exits | `C > 1.05 * FillPrice` |

## When it buys and sells

| You write | Decided on | Filled at |
|---|---|---|
| `EntrySetup`, `ExitRule` | the close | the next bar's open |
| with `EntryTime: ThisClose` or `ExitTime: ThisClose` | the close | that same close |
| with `EntryLimit: 0.98 * C` | the close | that price or lower during the next bar, or no buy |
| with `EntryStop: 1.02 * C` | the close | that price or higher during the next bar, or no buy |
| with `ExitLimit: 1.05 * FillPrice` | the close | that price or higher during the bar |
| with `ExitStop: 0.95 * FillPrice` | the close | that price or lower during the bar; the open when it opens below |

## How much it buys

- `QtyType: Percent`, `Quantity: 30`: 30% of the account in each position. The most is 100, and `0.3` means 0.3%.
- `QtyType: Value`, `Quantity: 5000`: 5,000 dollars in each position.
- `QtyType: Shares`, `Quantity: 10`: 10 shares. This is what you get without a `QtyType`.
- `MaxPositions: 3`: at most three positions at a time. Without it there is no limit, and without `AccountType: Cash` the
  account may borrow.

## Five mistakes the check finds

| The check says | Why | Do this |
|---|---|---|
| `Referenced Import CSV source is missing` | The price file is not where the script says | Put it beside the script, or add `--bind prices.csv=/path/to/prices.csv` |
| `No Strategy blocks found` | There is no `Strategy: Name` line, or it is misspelled | Add the line, at the left edge |
| `unknown RealTest setting` | The item belongs in another section, or is misspelled | `QtyType`, `QtyRound` and the like go into the `Strategy` |
| `Unknown variable 'barshedl'` | A word in a formula is misspelled | Correct it: `BarsHeld` |
| `is the name of a built-in variable or function` | Your own name is one that PhotonTest uses, such as `Close` | Choose another, such as `MyClose` |

## Where to go next

- Placing the orders by hand each evening: [The evening run](EVENING_RUN.md)
- Stops, targets and other orders: [Order types](../RTS_LANGUAGE.md#9-order-types)
- All words: [Formulas](../RTS_LANGUAGE.md#7-formulas); all strategy items: [Strategy items](../RTS_LANGUAGE.md#8-strategy-items)
- Another symbol's price in a formula: [Extern](../RTS_LANGUAGE.md#extern)
- Several strategies in one account: [Portfolio books](PORTFOLIO_BOOKS.md)
- Is the result any good? `photontest robust dip.rts` asks [questions about it](IMPORT_REALTEST_SCRIPT.md#questions-about-one-result-photontest-extension)
