"""A weights book for the evening: it decides after the close and trades at the next open.

    python examples/weight_books/next_open_book.py      # runs the book, and writes next_open_demo.csv for the script

Two textbook rules on SPY, QQQ and IWM: hold what is above its 200-day average, and hold the stronger half by the last six
months. Made-up prices (one every weekday, holidays too), so the results
mean nothing. With real US prices add the option "calendar": "XNYS", for the last session of the month. A teaching example, not a recommended strategy.
Guide: docs/guides/WEIGHT_BOOKS.md, "Which slot?".
"""
from __future__ import annotations

from pathlib import Path

import photontest as pt
from photontest import tree as t
from photontest.data_sources.public_demo import daily_demo


@pt.column(warmup=lambda days=200: days)
def above_average(bars, days=200):
    """An equal part of the account in each symbol above its average, the rest in cash."""
    up = bars.C > bars.C.rolling(days).mean()
    return up / bars.C.notna().sum(axis=1).clip(lower=1).to_numpy()[:, None]


@pt.column(warmup=lambda days=126: days + 1)
def strongest(bars, days=126, top=1):
    """The `top` symbols that rose most over `days` days, in equal parts."""
    rank = (bars.C / bars.C.shift(days)).rank(axis=1, ascending=False)
    return (rank <= top) / top


NEXT_OPEN_BOOK = t.book(
    t.node("Average", t.leaf(above_average, days=200), slot="next_open", weight=0.6),
    t.node("Strongest", t.leaf(strongest, days=126, top=1), slot="next_open", weight=0.4,
           overlays=[t.rebalance("month_end")]),
)


def main() -> None:
    data = daily_demo("2017-01-03", "2023-12-29")
    core = pt.weights("Core", NEXT_OPEN_BOOK)
    result = pt.run_backtest_advanced_fast(core, data, initial_capital=1_000_000, options={
        "fee_model": "commission", "commission_rate": 2.0, "check_columns": True})  # 2 basis points a side
    print(pt.summary(result))
    print("fills", result["target"]["metrics"]["fill_count"])
    print(pt.latest_weights(core, data))  # tonight's decision, for the next open

    out = Path(__file__).with_name("next_open_demo.csv")
    data[["O", "H", "L", "C", "V"]].to_csv(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
