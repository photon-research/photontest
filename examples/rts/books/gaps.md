# RTS and Python comparison

These comparisons use PhotonTest 0.10.2, checkout `b63345b01` and matching Rust build `c627162fe2433057`. The two shipped reference cases passed. The Python and RTS runs in each row use the same price history. The RTS scripts close at the end of the test. The Python originals leave open positions marked to market. See [Measured history](README.md#measured-history) for the latest Starter Book run.

| Book | Python annual return / Sharpe / closed trades | RTS annual return / Sharpe / closed trades | Trade match | Classification |
| --- | --- | --- | ---: | --- |
| Starter Book | 6.15% / 0.921 / 1,350 | 6.17% / 0.923 / 1,336 | 98.30% | Material difference in trade count |
| Core-satellite | 7.56% / 0.724 / 783 | 7.57% / 0.726 / 786 | 99.62% | Small |

The sleeve-by-sleeve comparison used annual return, Sharpe, drawdown and closed trades. Each matched trade has the same sleeve, symbol, direction and entry and exit session. Trade match uses the larger closed-trade count as the denominator. The sleeve return calculations use the same starting capital on both routes and add the marked profit or loss of that sleeve inside the book.

- **Starter Book.** The Python run closed 23 QQQ positions on the same close as entry. The RTS example skips those purchases when the two signals coincide, avoiding a position that would otherwise stay open. It also sells remaining positions on the last session. Together these changes move the closed-trade match below 99%. Unmatched trades represent 0.18% of absolute trade P&L.
- **Core-satellite.** Every Python trade matches. The three extra RTS closes were still open in Python on the final day. The cash limit is applied with `QtyFinal` in RTS. That sizes the fill in cash at execution and can differ from the Python order size frozen at the prior close. The change in matched size represents 0.61% of Python’s total absolute trade P&L.

The original Core-satellite IEF gate has a **bug in the example description**. It checks whether the SPY strategy holds **IEF**, which it never does. SPY and IEF both opened on August 1, 2002 in the Python run. The RTS port retains that rule. A minimal witness is a core restricted to SPY and a defense restricted to IEF with `EntrySetup: Extern(@CoreTrendSPY, Shares = 0)`. Give both symbols a valid quote on the first two sessions. The results can contain both holdings.

## Small reproductions for release gaps

Use a daily Parquet file with two symbols, AAA and BBB, for January 6, 7, 8 and 10, 2025. For each symbol, set all four price fields to 10, 11, 12 and 13 on those dates and use positive volume. Start with this script. Run each change separately with `photontest -test repro.rts --core rust_only --output repro-results`.

```rts
Settings:
    DataFile: tiny.parquet
    AccountSize: 100000
    BarSize: Daily

Strategy: Ordinary
    Side: Long
    EntrySetup: 1
    QtyType: Percent
    Quantity: 10
```

| Gap | Change | Observed |
| --- | --- | --- |
| Open holdings at test end | Set `EndOfTestExits: False` in Settings. | Rust refuses the RTS report, which requests open positions. The shipped scripts use terminal sales. |
| Cash limit with order reduction | Add `Reduce: True` to Ordinary, add a second copy named Other, and append `Combined:` with `MinFreeCash: 0`. | Rust refuses Reduce with this cash floor. Core-satellite uses a cash limit in the final share calculation instead. |
| Account cap over two order modes | Add a second strategy with `DynamicSizing: True`, `QtyType: Percent`, `Quantity: 10`. Append `Combined:` with `MaxExposure: 100`. | Rust refuses the group because it mixes a target-based strategy with an ordinary one. Starter keeps the authored target weights and fills. |
| Entry and exit on one close | Use `EntrySetup: Symbol = $AAA and C = 11`, `EntryTime: ThisClose`, `ExitRule: C >= 11` and `ExitTime: ThisClose`. Use the same rule and times in the native API. | The Python API buys and sells January 7. RTS buys January 7 and sells January 8. |
