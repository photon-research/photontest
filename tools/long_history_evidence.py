"""How close each row of ``photontest.long_history.FUNDS`` comes to its real fund, on Yahoo's prices of today.

    python tools/long_history_evidence.py                     # every fund, as lines for the table
    python tools/long_history_evidence.py "DIA 1 ^DJI 0" ...  # tries other rows: fund, times, source, fee
    python tools/long_history_evidence.py --far               # the funds whose source is itself continued: against that older source

The first five days are left out, and calendar years with fewer than 120 days for the worst year."""
from __future__ import annotations

import sys

import pandas as pd

from photontest.data import _yahoo_bars_to
from photontest.long_history import BILL, FUNDS, simulate

#: Days on which Yahoo's series is broken after the time that it is used for.
BROKEN = {"^RUTTR": ["2015-10-20", "2015-10-21"]}


def measure(name: str, times: int, source: str, fee: float) -> str:
    today = pd.Timestamp.now().normalize()
    real, base, bills = (_yahoo_bars_to(symbol, today - pd.Timedelta(days=30)) for symbol in (name, source, BILL))
    both = real.index.intersection(base.index)
    made = simulate(base.loc[both, list("OHLC")], bills["C"], times, fee)["C"].pct_change()
    pair = pd.DataFrame({"real": real.loc[both, "C"].pct_change(), "made": made}).dropna().iloc[5:]
    pair = pair[~pair.index.isin(pd.DatetimeIndex(BROKEN.get(source, [])))]
    by = lambda period: (1 + pair).groupby(pair.index.to_period(period)).prod() - 1
    year, month = by("Y")[pair.groupby(pair.index.to_period("Y")).size() >= 120], by("M").iloc[1:-1]
    a_year = (1 + pair).prod() ** (252 / len(pair))
    gap = (year["made"] - year["real"]) * 100
    worst = gap.abs().idxmax()
    ok = (abs(a_year["made"] - a_year["real"]) * 100 <= 1.05 * max(abs(times), 1) and abs(gap[worst]) <= 12 * max(abs(times), 1)
          and (max(pair.corr().iloc[0, 1], month.corr().iloc[0, 1]) >= 0.95 or not times))
    return (f"{name:<5} {times:>2} {source:<8} {fee:<4g} {(a_year['made'] - a_year['real']) * 100:>5.1f} {gap[worst]:>6.1f} {worst.year} "
            f"{pair.corr().iloc[0, 1]:.3f} {month.corr().iloc[0, 1]:.3f} {month['made'].std() / month['real'].std():.2f}"
            + ("" if ok else "   <- out"))


def main(rows: list[str]) -> None:
    far = rows == ["--far"]
    given = [row.split() for row in rows if not far] or [(name, *fund[:3]) for name, fund in FUNDS.items()]
    for name, times, source, fee in given:
        if far:
            if source not in FUNDS:
                continue
            source, fee = FUNDS[source].source, float(fee) + abs(int(times)) * FUNDS[source].fee
        try:
            print(measure(name, int(times), source, float(fee)), flush=True)
        except (ValueError, KeyError) as error:
            print(name, source, "no data:", error)


if __name__ == "__main__":
    main(sys.argv[1:])
