"""Exchange rates for an account that counts in one currency: the European Central Bank's daily reference rates.

They are free, begin on 1999-01-04 and need no key. The Bank sets them at about 14:10 in Frankfurt on working days and
shows them at about 16:00. The whole table is saved on this computer and asked for again when a newer day is due.
"""
from __future__ import annotations

import io
import time
import warnings
from pathlib import Path
from typing import Mapping
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
SOURCE = "European Central Bank"
#: Currencies some exchanges quote in parts: pence, agorot, cents. The case matters: GBp is a hundredth of GBP.
PARTS = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ILA": ("ILS", 100.0), "ZAc": ("ZAR", 100.0), "ZAC": ("ZAR", 100.0)}


def currency_code(name: object) -> str:
    """The currency's code as rates are kept: capitals, but GBp, ILA and ZAc stay the parts they are."""
    text = str(name or "").strip()
    return text if text in PARTS else text.upper()


def ecb_rates(through: pd.Timestamp | None = None) -> pd.DataFrame:
    """Units of each currency for one euro, by day. ``through``: the last day the run needs."""
    path = Path.home() / "PhotonTest" / "data" / "rates" / "ecb.parquet"
    saved = pd.read_parquet(path) if path.is_file() else None
    now = pd.Timestamp.now(tz="Europe/Berlin")
    due = (now - pd.Timedelta(hours=16, minutes=15)).tz_localize(None).normalize()
    due = due - pd.Timedelta(days=max(due.dayofweek - 4, 0))
    if through is not None:
        due = min(due, through)
    if saved is not None and (saved.index[-1] >= due or time.time() - path.stat().st_mtime < 3000):
        return saved
    try:
        with urlopen(Request(ECB_URL, headers={"User-Agent": "PhotonTest"}), timeout=60) as answer:
            table = pd.read_csv(io.BytesIO(answer.read()), compression="zip", index_col=0, na_values="N/A")
        table.index = pd.to_datetime(table.index)
        table = table.dropna(axis=1, how="all").sort_index().astype(float)
    except (OSError, ValueError) as exc:
        if saved is None:
            raise ValueError(f"Could not read the exchange rates of the {SOURCE} ({exc}). Check the internet connection "
                             "and try again.") from exc
        warnings.warn(f"Could not read new exchange rates of the {SOURCE} ({exc}). This run uses the saved ones through "
                      f"{saved.index[-1].date()}.")
        return saved
    from photontest.data import save_parquet

    save_parquet(table, path)
    return table


def _from_pairs(code: str, account: str, pairs: Mapping[str, pd.Series]) -> pd.Series | None:
    """The rate from pairs in the script's own data (AUDUSD or USDAUD), else over the dollar."""
    def direct(one: str, other: str) -> pd.Series | None:
        if one == other:
            return pd.Series(1.0, index=[pd.Timestamp("1900-01-01")])
        return pairs[one + other] if one + other in pairs else 1.0 / pairs[other + one] if other + one in pairs else None

    rate = direct(code, account)
    if rate is None:
        ours, theirs = direct(account, "USD"), direct(code, "USD")
        if ours is not None and theirs is not None:
            days = ours.index.union(theirs.index)
            rate = (theirs.reindex(days).ffill() / ours.reindex(days).ffill()).dropna()
    return rate


def account_rates(account: str, codes: list[str], days: pd.DatetimeIndex, pairs: Mapping[str, pd.Series],
                  before: bool = False) -> tuple[list[np.ndarray], list[str], list[str]]:
    """The money of ``account`` for one unit of each currency on each of ``days``, what is to say about them and where they
    are from: the last rate known on that day, with ``before`` the last one of an earlier day. Ahead of a currency's first rate, that one."""
    table: pd.DataFrame | None = None
    rows, notes, sources = [], [], []
    for name in codes:
        code, parts = PARTS.get(name, (name, 1.0))
        rate, source = _from_pairs(code, account, pairs), "the script's own prices"
        if rate is None:
            table = ecb_rates(days[-1]) if table is None else table
            euro = {one: pd.Series(1.0, index=table.index) if one == "EUR" else table.get(one) for one in (code, account)}
            missing = [one for one, column in euro.items() if column is None]
            if missing:
                raise ValueError(f"No exchange rate for {missing[0]}: the {SOURCE} has none. Add the pair to the script's "
                                 f"data, for example {missing[0]}USD.")
            rate, source = (euro[account] / euro[code]).dropna(), f"the {SOURCE}"
        sources += [source] if code != account else []  # pence in pounds need no rate
        at = np.searchsorted(rate.index, days, side="left" if before else "right") - 1
        rows.append(rate.to_numpy(dtype=float)[np.maximum(at, 0)] / parts)
        if at[1:2].min(initial=0) < 0:  # the first day is only the one before the data
            notes.append(f"{code}: no exchange rate from {source} before {rate.index[0].date()}; the first one is used "
                         "for the days before.")
        old = np.flatnonzero((at >= 0) & (days - rate.index[np.maximum(at, 0)] > pd.Timedelta(days=10)))
        if len(old) and len(rate) > 1:
            notes.append(f"{code}: no new exchange rate from {source} for more than 10 days on "
                         f"{days[old[0]].date()} and {len(old) - 1} other days; the last one is used.")
    return rows, notes, sorted(set(sources))
