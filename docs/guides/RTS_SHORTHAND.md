# Shorthand: one book in fewer lines

This guide writes one small textbook book twice: once in plain RealTest (`demo_long.rts`, 89 lines) and once with
PhotonTest shorthand (`demo_short.rts`, 56 lines). The book is a teaching example on generic ETFs, not a
recommended strategy: an RSI(2) dip on SPY and QQQ, a moving-average trend on SPY, a 120-day momentum rotation and an
overnight hold after a down day.

Both import to the same strategies and make the same trades. The shorthand is a **PhotonTest addition**, not
RealTest: PhotonTest turns it into plain RealTest text when it imports the script, so the engine, the Rust core and
live see only ordinary strategies. [RTS_LANGUAGE.md](../RTS_LANGUAGE.md) defines each keyword
("Short forms" and "Ensembles" in section 6).

## Run it

Both scripts read free daily Yahoo prices of SPY, QQQ, IWM, GLD and TLT. The first run downloads and saves them. In
PhotonDesk both are in the Library, under RTS Examples:

```bash
photontest -check demo_short.rts
photontest -test demo_short.rts
photontest expand demo_short.rts > demo_expanded.rts
```

## What changed, one line each

| Long form | Short form | Why the trades stay the same |
|---|---|---|
| `Using: Base` in all 8 strategies | `Default: Base` once | Every strategy without `Using:` uses Base. |
| `Side: Long` in every strategy | `Side: Long` in the template | Plain RealTest: a strategy's own item replaces its template's. |
| `(Symbol = $SPY or Symbol = $QQQ) and Oversold`, `Quantity: SizeDip * IF(Symbol = $QQQ, 2 / 3, 1 / 3)` | `Symbols: QQQ 2, SPY 1`, `Quantity: SizeDip` | The weights become the same `IF(Symbol = $QQQ, 2 / 3, 1 / 3)`. |
| `EntrySetup: X` and `ExitRule: not X` | `Hold: While X` | Hold writes exactly those two items. |
| `ExitRule: 1` and `ExitTime: NextOpen` | `Hold: Overnight` | Hold writes exactly those two items, over the template's `ExitTime`. |
| three `ma_trend__N` blocks, each `SizeTrend / 3` | one block with `MA(C, Ensemble(50, 100, 200))` | The copies are named `ma_trend__50`, `__100`, `__200`, each `(SizeTrend) / 3`. |
| three `rotation__N` blocks, each `SizeRotation / 6` | one block with `Ensemble(1, 2, 3)` and `SizeRotation / 2` | Each copy gets `(SizeRotation / 2) / 3`, which is `SizeRotation / 6`. |

## Side by side

The RSI(2) dip, long:

<!-- file: demo_long.rts -->
```rts
Strategy: index_dip
    Using: Base
    Side: Long
    EntrySetup: (Symbol = $SPY or Symbol = $QQQ) and Oversold
    ExitRule: not Oversold
    Quantity: SizeDip * IF(Symbol = $QQQ, 2 / 3, 1 / 3)
```

and short (the template says `Side: Long`; `Default: Base` gives the `Using:`):

<!-- file: demo_short.rts -->
```rts
Strategy: index_dip             // 1. RSI(2) dip: QQQ, SPY 2 : 1 while RSI(2) is below 10
    Symbols: QQQ 2, SPY 1
    Hold: While Oversold
    Quantity: SizeDip
```

The trend sleeve is three blocks in the long form, one per moving-average length, each one third of the size:

<!-- file: demo_long.rts -->
```rts
Strategy: ma_trend__50
    Using: Base
    Side: Long
    EntrySetup: Symbol = $SPY and C > MA(C, 50)
    ExitRule: not (C > MA(C, 50))
    Quantity: SizeTrend / 3
```

(`ma_trend__100` and `ma_trend__200` are the same with 100 and 200.) In the short form one block says it once:

<!-- file: demo_short.rts -->
```rts
Strategy: ma_trend              // 2. SPY above its 50-, 100- and 200-day average, one third each
    Symbols: SPY
    Hold: While C > MA(C, Ensemble(50, 100, 200))
    Quantity: SizeTrend
```

The rotation holds the 3 ETFs with the best 120-day return with weights 3 : 2 : 1, written as three layers:

<!-- file: demo_long.rts -->
```rts
Strategy: rotation__1
    Using: Base
    Side: Long
    EntrySetup: InRotation and MomRank <= 1
    ExitRule: MomRank > 1
    Quantity: SizeRotation / 6
```

<!-- file: demo_short.rts -->
```rts
Strategy: rotation              // 3. the 3 of 5 ETFs with the best 120-day return, weights 3 : 2 : 1
    EntrySetup: InRotation and MomRank <= Ensemble(1, 2, 3)
    ExitRule: MomRank > Ensemble(1, 2, 3)
    Quantity: SizeRotation / 2
```

`Ensemble(1, 2, 3)` appears twice with the same text, so it is one axis: the copy for 2 reads 2 in both places.

## The whole short book

<!-- file: demo_short.rts -->
```rts
// Textbook demo book, short form. Guide: docs/guides/RTS_SHORTHAND.md

Import:
    DataSource: Yahoo
    IncludeList: SPY, QQQ, IWM, GLD, TLT
    StartDate: 2004-11-18
    EndDate: Latest

Settings:
    AccountSize: 1000000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Parameters:
    SizeDip: 40
    SizeTrend: 30
    SizeRotation: 30

Data:
    Rsi2: RSI(C, 2)
    Oversold: Rsi2 < 10
    MarketUp: Extern($SPY, C > MA(C, 200))
    InRotation: Symbol = $SPY or Symbol = $QQQ or Symbol = $IWM or Symbol = $GLD or Symbol = $TLT
    MomRank: #Rank IF(InRotation, ROC(C, 120), -999)

Template: Base
    Side: Long
    EntryTime: ThisClose
    ExitTime: ThisClose
    QtyType: Percent
    QtyRound: 0
    Commission: 0

Default: Base

Strategy: index_dip             // 1. RSI(2) dip: QQQ, SPY 2 : 1 while RSI(2) is below 10
    Symbols: QQQ 2, SPY 1
    Hold: While Oversold
    Quantity: SizeDip

Strategy: ma_trend              // 2. SPY above its 50-, 100- and 200-day average, one third each
    Symbols: SPY
    Hold: While C > MA(C, Ensemble(50, 100, 200))
    Quantity: SizeTrend

Strategy: rotation              // 3. the 3 of 5 ETFs with the best 120-day return, weights 3 : 2 : 1
    EntrySetup: InRotation and MomRank <= Ensemble(1, 2, 3)
    ExitRule: MomRank > Ensemble(1, 2, 3)
    Quantity: SizeRotation / 2

Strategy: overnight_dip         // 4. buy SPY at the close after a down day in an uptrend, sell next open
    Symbols: SPY
    EntrySetup: MarketUp and C < C[1]
    Hold: Overnight
    Quantity: 20
```

## Quantity in an ensemble

`Quantity` is the size when every copy is on; each copy gets `Quantity / count`. In the rotation, `SizeRotation / 2`
over three copies gives each copy `(SizeRotation / 2) / 3`. Rank 1 satisfies all three copies (`MomRank <= 1`,
`<= 2` and `<= 3`), so it holds SizeRotation/2; rank 2 holds two copies, SizeRotation/3; rank 3 one copy,
SizeRotation/6. Together that is SizeRotation, the same 3 : 2 : 1 as the long form.

## Exactness

The short form prints its arithmetic in a fixed way, so check the numbers when you shorten a book by hand:

- `(SizeRotation / 2) / 3` equals `SizeRotation / 6` for every size, because halving a number is exact. That is luck
  of the 2: `(11 / 3) / 3` is 1.222222222222222 but `11 / 9` is 1.2222222222222223.
- `(SizeTrend) / 3` is `SizeTrend / 3`, and `(SizeDip) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)` is the long form's
  product: the same operations in the same order.
- Weights print as `w / S` (S their sum), or as written when S is exactly 1: `2 / 3` and `1 / 3` for `QQQ 2, SPY 1`.
- A hand-written ensemble that divides first can differ in the last bit: `Size / 9 * IF(...)` and the ensemble's
  `(Size * IF(...)) / 9` can round differently, so share counts can then differ by a few parts in 10^14 while the
  trades stay on the same days at the same prices.

## What `-check` says

`photontest -check` names the PhotonTest additions a script uses and prints one line per ensemble:

<!-- check: demo_short.rts -->
```text
PhotonTest additions (not RealTest): Default template, Hold, Symbols, Ensemble()
ma_trend -> 3 copies: 50,100,200 (Quantity / 3)
rotation -> 3 copies: 1,2,3 (Quantity / 3)
check: ok. Prices and history are checked by the test.
```

`photontest -check --realtest demo_short.rts` reports each of those additions as an error, because they are not part of
the RealTest script language. The expanded script below passes it.

## What `expand` prints

`photontest expand demo_short.rts` prints the plain RealTest script the run imports: templates merged into each
strategy, shorthand written out, ensembles as their copies. The first trend copy:

<!-- expand: demo_short.rts -->
```rts
Strategy: ma_trend__50
    Side: Long
    EntryTime: ThisClose
    ExitTime: ThisClose
    QtyType: Percent
    QtyRound: 0
    Commission: 0
    EntrySetup: Symbol = $SPY and (C > MA(C, 50))
    ExitRule: not (C > MA(C, 50))
    Quantity: (SizeTrend) / 3
```

The RSI(2) dip, with `Symbols` and `Hold` written out:

<!-- expand: demo_short.rts -->
```rts
    EntrySetup: InSet(Symbol, $QQQ, $SPY) and (Oversold)
    ExitRule: not (Oversold)
    Quantity: (SizeDip) * IF(Symbol = $QQQ, 2 / 3, 1 / 3)
```

The overnight hold:

<!-- expand: demo_short.rts -->
```rts
    EntrySetup: Symbol = $SPY and (MarketUp and C < C[1])
    ExitRule: 1
    ExitTime: NextOpen
```

Each ensemble also gets a StatsGroup named after its block, so the book's reports can show the ensemble as one
sleeve and as its copies. It has no limits, so it changes no trade:

<!-- expand: demo_short.rts -->
```rts
StatsGroup: rotation
    Using: rotation__1, rotation__2, rotation__3
```

## How it was checked

The two books in this guide were run on a made-up five-ETF panel (1,500 business days) on the Rust core: both made
the same 991 trades with identical equity, and every strategy traded. `photontest -check` and
`photontest expand` output above is copied from that run.
