# The evening run

For people who place their orders by hand. One command each evening gives you tomorrow's orders for all your scripts, with the
sizes for what your broker really shows. It sends nothing to a broker.

```bash
photontest evening dip.rts trend.rts   # the first evening: the scripts to follow
photontest evening                     # every evening after that, when the US market has closed
```

1. It downloads the day's prices and asks one question.
2. You compare with the list of positions at your broker and type `y` or what is different.
3. The page with the orders appears, and is saved as `PhotonTest/evening/today.txt` in your home folder. Place the orders
   before the time after "Good until".

## The question

```text
What does your broker show now?
  1. IWM       40   dip: bought 12/18/26 at 268.10
  2. QQQ       60   dip: bought 60 at 512.10, limit 512.10
  3. SPY        0   dip: sold 100 at the open, 731.20
  4. SPY      200   yours:
     SPY      200   in all
y = exactly this, n = I placed none of the orders, or what is different, such as "2 30 @ 512.10".
```

The numbers are what should be there now if the orders went as the day's prices say. A `?` means that the prices cannot tell,
so that line needs your number. What you type is the truth, and the next orders start from it.

| You type | It means |
|---|---|
| `y` | My broker shows exactly this |
| `n` | I placed none of the orders, so everything is as it was |
| `2 40` | Number 2 is 40, the rest is as listed |
| `2 40 @ 511.80` | The same, and I paid 511.80. Without a price it takes the open, or the limit |
| `dip IWM 15 2026-12-01 @ 268.10` | Shares that are not in the list: whose, how many, the day you bought them and the price |
| `yours SPY 200` | My own shares. They are never traded; they only make the sum right |
| `dip value 98400` | What the script's money is worth now, shares and cash together |

Several answers get a comma between them: `1 40, 2 60`. With one script you can leave out its name. When two scripts hold the
same symbol, your broker shows only the sum; change the line of the script whose order went differently.

On the first evening the list is empty. Type `y` when the script holds nothing yet. Its money is the script's `AccountSize`
until you give a `value`.

At a keyboard you just type. Without one, the page with the question ends with the command that answers it, such as
`photontest evening --shows "y"`.

## What the page does with your answer

- **A buy that did not happen** stays missed. The script buys again only if its rules say so again.
- **A sale that is not finished** goes on at the next open. Nothing of that symbol is bought before the shares are gone.
- **Two sales of the same shares**, a stop and a target, must be entered as one order that cancels the other (OCO).
- **A dividend** goes to the script's cash as an estimate. `value` corrects it.
- **A symbol without new prices**, such as a halted stock, gets no order and is named on top. The other orders go on.
- **A second page for the same open** says so. Place only what is not waiting at your broker yet.

Mistyped? The page ends with what your broker should show and with the command that corrects it.

## The first line of the page

| First line | What to do |
|---|---|
| `ORDERS READY` | Place them |
| `NOTHING DUE` | Nothing |
| `CHECK THE ACCOUNT` | Answer the question |
| `WAITING FOR PRICES` | Run it again later |
| `EXPIRED` | That open is over. Run it again after the close |
| `NO SHEET`, `NOT POSSIBLE YET` | Read why on the page |

With several scripts there is one such line for each, and one that fails does not hold up the others. Every page without orders
ends with the command to run next. Older pages are in the folder `old`.

## Good to know

- Add a script on any evening: `photontest evening new.rts`. Stop one: `photontest evening --drop old.rts`.
- With `OrdersMode: Template` in `dip.rts`, `today_dip.csv` is the file for your broker. It exists only when the template can
  carry all orders on the page.
- It cannot follow every script yet and says so by name: trades at the close, short sales, adding to a position, selling in
  stages (`ExitQty`), rules that read their own past trades (`S.Equity`, `T.` words), intraday bars and `Learn`.
