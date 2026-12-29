"""``LongHistory: True`` in a script's Import section: simulated daily bars before a fund's first real one, from its index, an older
mutual fund or the fund it multiplies. The table below is all there is to add a fund; ``tools/long_history_evidence.py`` measures
a row on Yahoo's prices of today."""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import numpy as np
import pandas as pd


class Fund(NamedTuple):
    times: int       # what the fund does with a day of its source: 3, -1, or 0 for a fund that only earns the bill rate
    source: str      # a fund of this table is itself continued by its own source
    fee: float       # percent a year, where the source does not pay one like it already
    # Measured while both existed, simulated minus real:
    a_year: float    # points a year
    worst: float     # points, in the calendar year with the largest difference
    worst_year: int
    daily: float     # correlation of the daily returns
    monthly: float   # and of the monthly ones, which tells more where the two are priced at different hours
    moves: float     # the size of its monthly moves, 1 is the real fund's


#: A fund is in here when, for each time it multiplies, a year differs by about a point on average and by 12 points at worst, and the
#: correlation is 0.95 or more: the daily one where both are priced at the same moment, else (bonds, gold, foreign stocks, bitcoin) the monthly.
FUNDS = {name: Fund(int(times), source, *map(float, (fee, a_year, worst)), int(year), *map(float, rest))
         for name, times, source, fee, a_year, worst, year, *rest in map(str.split, """
SPY    1 VFINX    0      0.0    0.8 1994 0.985 0.998 1.00
IVV    1 SPY      0      0.0    0.5 2016 0.993 0.999 1.00
VOO    1 SPY      0      0.0    0.5 2014 0.999 1.000 1.00
QQQ    1 ^NDX     0     -0.6    2.5 1999 0.981 0.999 1.00
QQQM   1 QQQ      0      0.0   -0.2 2023 0.999 1.000 1.00
IWM    1 ^RUTTR   0      0.1    1.5 2000 0.989 0.999 1.00
IJR    1 NAESX    0     -0.6   10.2 2009 0.972 0.976 0.99
IJH    1 MDY      0     -0.2   -0.5 2021 0.989 0.999 1.00
VTI    1 VTSMX    0     -0.1   -0.7 2024 0.995 0.999 1.00
VTV    1 VIVAX    0     -0.2   -0.7 2026 0.994 0.999 1.00
VUG    1 VIGRX    0     -0.1   -0.3 2013 0.993 0.998 1.00
IWD    1 VIVAX    0     -0.1   -5.7 2001 0.984 0.986 1.00
IWF    1 VIGRX    0      0.8    7.9 2001 0.981 0.986 0.97
EFA    1 VGTSX    0      0.3    9.7 2009 0.960 0.984 1.01
VEA    1 VGTSX    0     -0.4    9.2 2009 0.976 0.989 1.00
VXUS   1 VGTSX    0     -0.1   -0.7 2023 0.986 0.999 1.00
VGK    1 VEURX    0     -0.1   -1.1 2010 0.978 0.998 1.00
EEM    1 VEIEX    0      0.0   -9.4 2025 0.937 0.978 0.95
VWO    1 VEIEX    0     -0.2   -1.8 2008 0.951 0.992 0.99
VNQ    1 VGSIX    0     -0.1    1.5 2014 0.994 0.999 1.00
IYR    1 VGSIX    0      0.7    5.2 2014 0.987 0.995 1.03
TLT    1 VUSTX    0      0.1  -11.4 2008 0.981 0.992 0.89
VGLT   1 VUSTX    0     -0.1    0.6 2020 0.984 0.999 1.00
IEF    1 VFITX    0     -0.3   -5.8 2011 0.945 0.983 0.70
IEI    1 VFITX    0      0.2    1.5 2011 0.954 0.974 1.18
VGIT   1 VFITX    0      0.0    0.5 2012 0.949 0.994 1.01
SHY    1 VFISX    0      0.1    1.1 2009 0.810 0.964 1.20
VGSH   1 VFISX    0      0.0    0.9 2020 0.800 0.966 1.20
AGG    1 VBMFX    0      0.0    3.0 2009 0.789 0.978 0.95
BND    1 VBMFX    0     -0.1    2.3 2009 0.826 0.986 0.96
BIL    0 ^IRX     0.14  -0.1    0.4 2022 0.243 0.948 0.93
SHV    0 ^IRX     0.15  -0.2   -1.6 2008 0.343 0.906 0.90
SGOV   0 ^IRX     0.09  -0.1    0.3 2022 0.562 0.989 0.96
GLD    1 GC=F     0.4    0.0   -0.6 2020 0.889 0.992 0.99
IAU    1 GC=F     0.25   0.1    0.8 2007 0.889 0.992 1.00
SLV    1 SI=F     0.5    0.1   -3.5 2025 0.898 0.995 1.00
IBIT   1 BTC-USD  0.25   0.3    4.8 2024 0.902 0.998 0.97
FBTC   1 BTC-USD  0.25   0.3    4.0 2024 0.902 0.998 0.97
ETHA   1 ETH-USD  0.25   0.1   -0.4 2026 0.901 0.999 0.99
SSO    2 SPY      0.89   0.2    1.0 2020 0.996 1.000 1.00
UPRO   3 SPY      0.91   0.3    3.1 2020 0.998 1.000 1.00
SPXL   3 SPY      0.91   0.4   -5.5 2009 0.997 1.000 0.99
SH    -1 SPY      0.88  -0.2   -3.1 2008 0.994 0.999 0.99
SDS   -2 SPY      0.89  -0.2   -7.2 2008 0.996 0.999 0.99
SPXU  -3 SPY      0.9    0.1   -1.9 2025 0.998 1.000 1.00
SPXS  -3 SPY      1      0.8    2.8 2009 0.998 0.999 1.00
QLD    2 QQQ      0.95   0.1    1.0 2008 0.996 1.000 1.00
TQQQ   3 QQQ      0.84   0.3    2.7 2020 0.999 1.000 1.00
PSQ   -1 QQQ      0.95   0.2    2.1 2008 0.993 0.999 1.00
QID   -2 QQQ      0.95   0.5    9.5 2008 0.996 0.999 1.01
SQQQ  -3 QQQ      0.95   0.4    5.9 2022 0.999 1.000 1.00
UWM    2 IWM      0.95   0.1    2.3 2020 0.997 1.000 1.00
URTY   3 IWM      0.95   0.2    5.7 2020 0.999 1.000 1.00
TNA    3 IWM      1      0.6    5.7 2020 0.999 1.000 1.00
RWM   -1 IWM      0.95   0.6    1.5 2020 0.996 0.999 1.00
TWM   -2 IWM      0.95   1.4    3.7 2008 0.997 0.999 1.00
TZA   -3 IWM      1      1.8    4.6 2011 0.999 0.999 1.01
DDM    2 DIA      0.95   0.1    0.9 2007 0.993 0.999 1.00
UDOW   3 DIA      0.95   0.0    1.4 2025 0.998 1.000 1.00
DOG   -1 DIA      0.95  -0.1   -2.9 2008 0.993 0.997 0.99
DXD   -2 DIA      0.95  -0.1   -8.2 2008 0.995 0.997 0.99
SDOW  -3 DIA      0.95   0.1    1.7 2022 0.999 1.000 1.00
MVV    2 MDY      0.95  -0.4   -2.6 2010 0.993 1.000 1.00
SAA    2 IJR      0.95   0.1   -2.3 2015 0.961 0.996 0.98
SOXL   3 SOXX     0.9    0.8    7.3 2020 0.997 1.000 1.00
SOXS  -3 SOXX     1      1.2    9.7 2022 0.998 0.999 1.00
TECS  -3 XLK      1      1.2    5.7 2009 0.995 0.997 0.98
CURE   3 XLV      0.95   0.4   -3.7 2011 0.979 0.998 1.01
LABU   3 XBI      0.95   1.1   11.9 2020 0.998 1.000 1.00
DRN    3 VNQ      0.95   0.6   11.0 2019 0.988 0.998 1.00
URE    2 IYR      0.95   0.2    4.0 2009 0.981 0.998 1.00
EET    2 EEM      0.95   0.2    1.7 2025 0.989 0.999 1.00
UBT    2 TLT      0.95  -0.8   -2.9 2011 0.985 0.999 1.00
TMF    3 TLT      1      0.0    5.4 2009 0.997 0.999 1.00
TBF   -1 TLT      0.95   0.5    1.4 2022 0.987 0.999 1.00
TBT   -2 TLT      0.92   1.1   14.5 2009 0.990 0.999 1.01
TMV   -3 TLT      1      1.1    6.6 2022 0.998 1.000 1.00
UST    2 IEF      0.95  -0.8   -2.1 2010 0.972 0.997 1.00
EFO    2 EFA      0.95   0.7    3.2 2023 0.836 0.991 0.97
TYD    3 IEF      1     -0.5    4.4 2009 0.883 0.960 0.97
UGL    2 GLD      0.95   1.2    8.2 2020 0.997 0.999 1.01
GLL   -2 GLD      0.95   0.8    2.8 2013 0.996 0.999 1.00
""".strip().splitlines())}

#: Percent a year above the 13-week Treasury bill that a fund pays on what it borrows. The one number chosen to fit, for all funds alike.
SPREAD = 0.5
BILL = "^IRX"

#: Sources that are wrong before this day: payouts are missing (a year then ends up to 9 points too low).
RIGHT_FROM = {"VFINX": "1986-12-31", "VFITX": "1993-12-31", "VFISX": "1993-12-31", "NAESX": "1990-12-31"}
#: Payouts that Yahoo books days after the price fell: (source, the day it fell, the day of the booking, payout as a share of the price).
LATE_PAYOUTS = (("VUSTX", "1992-12-11", "1992-12-31", 0.06),)


def simulate(base: pd.DataFrame, bills: pd.Series, times: int, fee: float) -> pd.DataFrame:
    """The bars (O, H, L, C, from any level) of a fund that makes ``times`` the day of ``base``. It pays the bill rate of the day before
    plus ``SPREAD`` on what it borrows, earns the bill rate on the cash of a fund that sells short, and pays its ``fee``."""
    rate = bills.shift().reindex(base.index, method="ffill")
    carry = -((times - 1) * rate + max(times - 1, 0) * SPREAD + fee) / 100 / 252
    before = base["C"].shift()
    growth = pd.DataFrame({name: (times * (base[name] / before - 1) if times else 0.0) + 1 + carry for name in "OHLC"}).iloc[1:]
    level = growth["C"].cumprod()
    bars = growth.mul(level / growth["C"], axis=0)
    return bars.assign(H=bars.max(axis=1), L=bars.min(axis=1))


def _source_bars(source: str, first: pd.Timestamp, load: Callable[[str, pd.Timestamp], pd.DataFrame]) -> pd.DataFrame:
    """The source's own bars on New York sessions up to ``first``, before them its own simulated ones."""
    from photontest.data import _new_york_sessions

    bars = load(source, first)[list("OHLC")]
    if source in FUNDS:
        return pd.concat([before[list("OHLC")] for before in (simulated_bars(source, bars, load),) if before is not None] + [bars])
    bars = bars.loc[RIGHT_FROM.get(source):first]
    bars = bars.reindex(_new_york_sessions(bars.index[0], first).index)  # a session that the source lacks: nothing moved
    bars["C"] = bars["C"].ffill()
    bars = bars.apply(lambda prices: prices.fillna(bars["C"])).dropna()
    for name, fell, booked, share in LATE_PAYOUTS:
        if name == source:
            late = (bars.index >= fell) & (bars.index < booked)
            bars = bars.mul(np.where(late, 1 + share, 1.0), axis=0)
    if not source.startswith("^"):
        return bars
    # Where an index has no opening price Yahoo repeats the close of the day before. Nobody could trade there, so the day's close stands in.
    return bars.assign(O=bars["O"].where(bars["O"] != bars["C"].shift(), bars["C"]))


def simulated_bars(symbol: str, real: pd.DataFrame, load: Callable[[str, pd.Timestamp], pd.DataFrame]) -> pd.DataFrame | None:
    """The bars of ``symbol`` before the first of its ``real`` ones, ending on that one's level; None when there is no source for them.
    Only the level comes from the real price: each day's move is the source's of that day. ``load(name, day)`` gives a symbol's bars
    of at least up to ``day``. Volume is 0, as for an index: a run refuses a missing one, and a rule that asks for volume does not trade."""
    fund = FUNDS.get(symbol.upper())
    if fund is None:
        return None
    first = real.index[0]
    base = _source_bars(fund.source, first, load)
    bars = simulate(base.loc[:first], load(BILL, first)["C"], fund.times, fund.fee)
    if not len(bars) or bars.index[0] >= first:
        return None
    bars = bars * (real["C"].iloc[0] / bars["C"].iloc[-1])
    return bars[bars.index < first].assign(V=0)


def described(symbol: str, bars: pd.DataFrame, load: Callable[[str, pd.Timestamp], pd.DataFrame]) -> dict[str, Any]:
    """What a run says about a symbol's simulated ``bars``."""
    def until(missing: pd.Series) -> str | None:
        """The last day of the stretch in which most bars lack something."""
        days = bars.index[missing & (missing.rolling(20, min_periods=1).mean() > 0.5)]
        return days[-1].date().isoformat() if len(days) else None

    fund = FUNDS[symbol.upper()]
    made_of = {1: fund.source, 0: "the 13-week Treasury bill rate"}.get(fund.times, f"{fund.times} times {fund.source}")
    if fund.source in FUNDS and (began := load(fund.source, bars.index[-1]).index[0]) > bars.index[0]:
        made_of += f", before {began.date()} from {FUNDS[fund.source].source}"
    return {"first": bars.index[0].date().isoformat(), "last": bars.index[-1].date().isoformat(), "source": made_of,
            "a_year": fund.a_year, "worst": fund.worst, "worst_year": fund.worst_year, "moves": fund.moves,
            "no_open_until": until(bars["O"] == bars["C"]), "closes_only_until": until(bars["H"] == bars["L"])}


def simulated_history(data: pd.DataFrame) -> dict[str, Any] | None:
    """What of a loaded frame is simulated: ``symbols`` (``described`` for each), ``until``, the last day on which one of them is, and
    ``note``, all of it in words for a run's notes. None when nothing is."""
    made = data.attrs.get("yahoo_simulated") or {}
    if not made or not len(data):
        return None
    first, held = data.index.get_level_values(0).min(), list(map(str, data.index.unique("symbol")))
    made = {symbol: facts for symbol, facts in made.items() if symbol in held and pd.Timestamp(facts["last"]) >= first}
    if not made:
        return None
    lines = [f"{symbol} through {facts['last']} from {facts['source']} ({facts['a_year']:+.1f} points a year, {facts['worst']:+.1f} in "
             f"{facts['worst_year']}" + (f", its moves {facts['moves']:g} times as large" if abs(facts["moves"] - 1) > 0.15 else "") + ")"
             for symbol, facts in made.items()]

    def through(key: str) -> str:
        return ", ".join(symbol + ("" if facts[key] == facts["last"] else f" through {facts[key]}") for symbol, facts in made.items()
                         if facts[key] and (key == "closes_only_until" or facts[key] != facts["closes_only_until"]))

    closes, opens = through("closes_only_until"), through("no_open_until")
    real_only = sorted(set(held) - set(made))
    note = ". ".join(filter(None, (
        f"Simulated history, not real prices: {'; '.join(lines)}",
        "In brackets: how far the same sum is from the real fund since then, on average and in its worst year",
        "Its volume is 0, so a rule that asks for volume does not trade in it",
        closes and f"Only closes are known of {closes}: open, high and low are that close",
        opens and f"No opens are known of {opens}: the close stands in",
        (closes or opens) and "There an order for the open fills at the close of that day",
        real_only and f"Real prices only: {', '.join(real_only[:10])}" + (f" and {len(real_only) - 10} more" if len(real_only) > 10 else ""))))
    return {"until": max(facts["last"] for facts in made.values()), "symbols": made, "note": note}


def mark_simulated(results: list[dict[str, Any]], data: pd.DataFrame) -> None:
    """Write ``simulated_history`` on each result row, and ``simulated: True`` on each trade entered on a simulated bar: a rule
    strategy's trades and the closed positions of a target strategy, which every screen shows as trades (``closed_trades``)."""
    made = simulated_history(data)
    if made is None:
        return
    last = {symbol: pd.Timestamp(facts["last"]) for symbol, facts in made["symbols"].items()}
    for row in results:
        row["simulated_history"] = made
        dates = pd.DatetimeIndex(pd.to_datetime(list(row["bar_dates"])))
        for trade in row.get("trades") or ():
            entry = trade.get("entry_date")
            entry = dates[entry] if isinstance(entry, (int, np.integer)) else pd.Timestamp(entry)
            if trade.get("symbol") in last and entry <= last[trade["symbol"]]:
                trade["simulated"] = True
        first = int(row.get("source_bar_offset") or 0)
        for episode in (row.get("target") or {}).get("trade_episodes") or ():
            if episode["symbol"] in last and dates[max(int(episode["opened_bar"]) - first, 0)] <= last[episode["symbol"]]:
                episode["simulated"] = True
