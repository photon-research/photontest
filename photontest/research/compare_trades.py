"""A trade file beside a finished run: since when do they differ, and which input explains it.

Both sides become orders, one per symbol, direction and day. The same three make a pair; what is left pairs with the nearest left
one within two sessions. The answer is one sentence about the first pair that differs. A cause is said only when it holds for 19
of 20 orders it should explain; otherwise the sentence says that the cause is not known."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from photontest.app_services.services.trade_import import COLUMN_ALIASES, ORDER_ALIASES, find_column, read_columns, read_csv
from photontest.research.capacity import _MADE_UP

KEY = ["strategy", "symbol", "side"]
_NOT_KNOWN = "I cannot tell why."
_NEEDS = {"day": "a day", "symbol": "a symbol", "side": "buy or sell", "shares": "the number of shares", "price": "a price"}
_KNOWN = "I know RealTest's, PhotonTest's and PhotonLive's trade lists and Alpaca's account activities, not yet IBKR's files."


@dataclass(frozen=True, eq=False)
class TradeComparison:
    """``line`` is the answer, ``notes`` say what was left out or restated. ``orders`` are both sides' orders beside each other
    (``_f`` the file, ``_r`` the run), ``differs`` marks the pairs that are not the same, ``first`` is the row of the first one, None
    when there is none."""
    line: str
    notes: tuple[str, ...]
    orders: pd.DataFrame
    first: int | None

    def to_dict(self) -> dict[str, Any]:
        """The same as plain data."""
        return {"line": self.line, "notes": list(self.notes), "first": self.first,
                "orders": json.loads(self.orders.to_json(orient="records", date_format="iso", date_unit="s"))}

    def __str__(self) -> str:
        parts = [self.line, *self.notes]
        if self.first is not None:
            near = self.orders.iloc[max(self.first - 2, 0):self.first + 3]
            parts += ["", pd.DataFrame({
                "day": [f"{day:%Y-%m-%d}" for day in near["day"]], "symbol": near["symbol"].tolist(),
                "": np.where(near["side"] > 0, "buy", "sell"),
                **{f"{who} {name}": near[f"{name}_{side}"].map(_number).tolist()
                   for who, side in (("file", "f"), ("run", "r")) for name in ("shares", "price")},
            }).to_string(index=False)]
        return "\n".join(parts)


def _day(day) -> str:
    return f"{day.day} {day:%b %Y}"


def _number(value) -> str:
    return "-" if pd.isna(value) else f"{value:,.4f}".rstrip("0").rstrip(".") if abs(value) >= 1 else f"{value:.4g}"


def _holds(rows, least: int = 3) -> bool:
    return len(rows) >= least and bool(np.mean(rows) >= 0.95)


def _count(number: int, word: str) -> str:
    return f"{number:,} {word}{'s' * (number != 1)}"


def _file_orders(path: str | Path, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, bool, pd.DataFrame, dict[str, int], pd.Timestamp]:
    """The file's fills in the shape of ``order_fills``; whether a backtest made them, not a broker; RealTest's Skip rows; how many
    rows could not be read, by reason; and the last day it names."""
    name = Path(path).name
    try:
        table = read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise ValueError(f"I cannot read {name}: it is no plain table with one row of names. {_KNOWN}") from None
    listed = all(find_column(table, column) for column in ("symbol", "side", "shares", "entry_date", "exit_date", "entry_price", "exit_price"))
    aliases = COLUMN_ALIASES if listed else ORDER_ALIASES
    if not listed and (lacking := [words for column, words in _NEEDS.items() if not find_column(table, column, aliases)]):
        raise ValueError(f"I cannot read {name}. I need a day, a symbol, buy or sell, the number of shares and a price. I found the columns "
                         f"{', '.join(map(str, table.columns[:12]))}; missing: {', '.join(lacking)}. {_KNOWN}")
    if "activity_type" in table:  # Alpaca's list also holds dividends, fees and transfers
        table = table[table["activity_type"] == "FILL"]
    # A US session can end after midnight UTC. Bars on weekends are a market that counts its days in UTC.
    zone = "America/New_York" if days.day_of_week.max() < 5 else "UTC"
    begun = "entry_date" if listed else "day"
    rows = max((read_columns(table, aliases, day_first=first, zone=zone) for first in (False, True)), key=lambda read: read[begun].isin(days).sum())
    rows["opened"] = rows[begun]
    rows["reason"] = next((table[column] for column in ("Reason", "exit_reason") if column in table), "")
    skipped = rows[rows["side"].str.startswith("skip")]
    rows = rows.drop(skipped.index)
    side = np.select([rows["side"].str.match("long|buy"), rows["side"].str.match("short|sell")], [1.0, -1.0], np.nan)
    parts = []
    for leg, sign in (("entry_", 1), ("exit_", -1)) if listed else (("", 1),):
        price, leaves = f"{leg}price", leg == "exit_"
        written = table.loc[rows.index, find_column(table, price, aliases)].str.extract(r"\.(\d+)")[0].str.len()
        part = pd.DataFrame({
            "strategy": rows.get("strategy", ""), "symbol": rows["symbol"], "side": side * sign, "day": rows[f"{leg}date" if listed else "day"],
            "shares": rows["shares"].abs(), "price": rows[price], "opened": rows["opened"],
            "profit": rows["pnl"] if leaves and "pnl" in rows else np.nan,
            "tick": 10.0 ** -written.groupby(rows["symbol"]).transform("max").fillna(2).clip(lower=2)})
        # A position still open at the end has no exit yet, only the price of the last day.
        parts.append(part[~(rows["reason"].isin(["end of test", *_MADE_UP]) | part["day"].isna() & part["price"].isna())] if leaves else part)
    fills = pd.concat(parts)
    needed = ("symbol", "side", "day", "shares", "price")
    fault = pd.Series(np.select([(fills["symbol"] == "") if column == "symbol" else fills[column].isna() for column in needed],
                                [f"no {column}" for column in needed], ""), index=fills.index)
    unread = fault[fault != ""].groupby(level=0).first()
    ends = [rows[column].max() for column in ("day", "entry_date", "exit_date") if column in rows]
    tested = listed and "entry_time_utc" not in table  # only PhotonLive's list has it
    return fills.drop(unread.index).reset_index(drop=True), tested, skipped, unread.value_counts().to_dict(), pd.Series(ends).max()


def _side_by_side(file: pd.DataFrame, run: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Both sides' orders in pairs, by day. ``late`` counts the sessions the file's order lies after the run's."""
    sides = []
    for fills, who in ((file, "_f"), (run, "_r")):
        orders = fills.assign(money=fills["shares"] * fills["price"]).groupby([*KEY, "day"], as_index=False).agg(
            shares=("shares", "sum"), money=("money", "sum"), profit=("profit", lambda values: values.sum(min_count=1)), opened=("opened", "min"),
            **{name: (name, "max") for name in ("tick", "basis", "account") if name in fills})
        orders["price"] = orders.pop("money") / orders["shares"]
        sides.append(orders.rename(columns=lambda name: name if name in KEY else name + who).assign(at=days.searchsorted(orders["day"])))
    pairs = sides[0].merge(sides[1], on=[*KEY, "at"], how="outer").assign(late=0)
    for late in (1, -1, 2, -2):
        of_file, of_run = (pairs.loc[pairs[f"shares_{other}"].isna(), [*KEY, "at"]].reset_index() for other in "rf")
        found = of_file.merge(of_run.assign(at=of_run["at"] + late), on=[*KEY, "at"])
        for name in pairs.columns[pairs.columns.str.endswith("_r")]:
            pairs.loc[found["index_x"], name] = pairs.loc[found["index_y"], name].to_numpy()
        pairs.loc[found["index_x"], "late"] = late
        pairs = pairs.drop(found["index_y"])
    pairs["day"] = pairs[["day_f", "day_r"]].min(axis=1)
    return pairs.sort_values(["day", "symbol", "strategy", "side"]).reset_index(drop=True)


def _basis(pairs: pd.DataFrame, least: float) -> pd.Series:
    """How many times the run's price the file's price is because of splits and dividends, 1 for the same basis. More than a fifth is
    never a fill of the same day. Less, down to ``least``, is a basis when a symbol's prices are all higher or all lower, buys and sells
    alike, and the distance only grows or only shrinks over time; a worse fill moves buys and sells opposite ways. Chance does that
    to a symbol with few orders too, so three of four symbols with other prices must show it."""
    symbol = pairs["symbol"]
    times = (pairs["price_f"] / pairs["price_r"])[pairs["late"] == 0].dropna()
    one_way = lambda moves: np.minimum((moves > least).groupby(symbol).mean(), (moves < -least).groupby(symbol).mean()) <= 0.05
    moved = ((times - 1).abs() > least).groupby(symbol).any() & (times.groupby(symbol).size() > 1)
    steady = moved & one_way(times - 1) & one_way(times.groupby(symbol).diff())
    if steady.sum() < 0.75 * moved.sum():
        steady[:] = False
    near = times.groupby(symbol).transform(lambda values: values.rolling(3, center=True).median()).fillna(times)  # one odd fill is no step
    basis = times.where((times > 1.2) | (times < 1 / 1.2), near.where(symbol.map(steady).reindex(times.index), 1.0)).reindex(pairs.index)
    return basis.groupby(symbol).ffill().groupby(symbol).bfill().fillna(1.0)


def _follows_the_account(pairs: pd.DataFrame, shares: pd.Series) -> bool:
    """Whether the file's sizes are the run's times how much more or less its own trades had made by then, for the strategy's own
    money or the whole account's."""
    closed = pairs["profit_f"].notna() | pairs["profit_r"].notna()
    entries = pairs["basis_r"].notna() & shares.notna()
    if pairs.loc[closed & pairs["shares_f"].notna(), "profit_f"].isna().any() or not closed.any():
        return False
    ahead = (pairs["profit_f"].fillna(0) - pairs["profit_r"].fillna(0))[closed]

    def fits(groups, money):
        expected = pairs["shares_r"].copy()
        for name in groups.unique():
            gained = ahead[groups[closed] == name].groupby(pairs["day"]).sum().sort_index().cumsum()
            rows = pairs.index[entries & (groups == name)]
            before = np.r_[0.0, gained.to_numpy()][gained.index.searchsorted(pairs.loc[rows, "day"], side="right")]
            expected[rows] *= 1 + before / pairs.loc[rows, money]
        return _holds(((shares - expected).abs() <= np.maximum(0.01 * expected, 1))[entries])

    return fits(pairs["strategy"], "basis_r") or fits(pd.Series("", index=pairs.index), "account_r")


def _no_price(data: pd.DataFrame | None, symbol: str, days: pd.Series) -> str | None:
    """Why the run could not trade ``symbol`` on ``days``, when its prices say so; the words are about the first of them."""
    if data is None:
        return None
    if symbol not in data.index.unique("symbol"):
        return f"Your prices do not hold {symbol}."
    had = pd.DatetimeIndex(data["C"].xs(symbol, level="symbol").dropna().index).tz_localize(None).normalize()
    if days.iloc[0] in had or not _holds(~days.isin(had), 1):
        return None
    return (f"Your prices for {symbol} end on {_day(had.max())}." if had.max() < days.iloc[0] else
            f"Your prices for {symbol} begin on {_day(had.min())}." if had.min() > days.iloc[0] else
            f"Your prices have none for {symbol} on that day.")


def _where_in_the_bar(rows: pd.DataFrame, data: pd.DataFrame | None) -> str | None:
    """The two points of the day at which the file and the run trade, when that explains their prices."""
    if data is None or rows.empty:
        return None
    bars = data.loc[data.index.get_level_values("symbol").isin(rows["symbol"].unique()), ["O", "C"]]
    bars = bars.groupby([pd.DatetimeIndex(bars.index.get_level_values("date")).tz_localize(None).normalize(), bars.index.get_level_values("symbol")])
    bars = pd.DataFrame({"open": bars["O"].first(), "close": bars["C"].last()}).reindex(pd.MultiIndex.from_frame(rows[["day", "symbol"]]))
    at = lambda price, point: (rows[price].to_numpy() / bars[point].to_numpy() - 1).__abs__() < 0.0015
    return next((f"the file trades at the {theirs}, your run at the {ours}" for theirs, ours in (("open", "close"), ("close", "open"))
                 if _holds(at("price", theirs) & at("price_r", ours))), None)


def _first_difference(pairs, tested, skipped, data) -> tuple[pd.Series, int | None, str]:
    """Which rows differ, the first of them and the sentence about it."""
    both = pairs["shares_f"].notna() & pairs["shares_r"].notna()
    shares, price = pairs["shares_f"] * pairs["basis"], pairs["price_f"] / pairs["basis"]
    pairs = pairs.assign(price=price)
    close_to = np.maximum.reduce([pairs["price_r"] * 0.0001, pairs["tick_f"], np.where(pairs["price_r"] >= 1, 0.005, 0)]) * 1.001
    apart = price - pairs["price_r"]
    # A broker's fill never has the backtest's price: there only another price altogether is a difference.
    other_price = both & (apart.abs() > (close_to if tested else 0.02 * pairs["price_r"]))
    # Restated shares are off by the dividends between a purchase and its sale, and by whole shares.
    restated = (pairs["basis"] != 1).groupby(pairs["symbol"]).transform("any")
    other_size = both & ((shares - pairs["shares_r"]).abs() > np.where(restated, np.maximum(0.02 * pairs["shares_r"], 1), 0.005 * pairs["shares_r"]))
    late = pairs["late"] != 0
    # With the same shares and prices a profit that is smaller on every trade is a cost.
    less = (pairs["profit_r"] - pairs["profit_f"])[both & ~other_price & ~other_size & ~late].dropna()
    less = less * np.sign(less.median()) if len(less) else less
    costs = pairs.index.isin(less.index[less > 0.005]) if tested and _holds(less > 0.005, 10) else np.zeros(len(pairs), dtype=bool)
    differs = ~both | late | other_price | other_size | costs
    if not differs.any():
        return differs, None, ""
    first = int(np.argmax(differs))
    row = pairs.iloc[first]
    verb, symbol = "buys" if row["side"] > 0 else "sells", row["symbol"]
    paired = pairs[both]
    if not both.iloc[first]:
        in_file = pd.notna(row["shares_f"])
        who, other = ("the file", "your run") if in_file else ("your run", "the file")
        same = pairs["symbol"] == symbol
        never = pairs.loc[same, "shares_r" if in_file else "shares_f"].isna().all()
        what = f"{who} {verb} {_number(row['shares_f' if in_file else 'shares_r'])} {symbol}, {other} {'never does' if never else 'does not'}"
        if in_file:
            why = _no_price(data, symbol, pairs.loc[same & ~both, "day"]) or _NOT_KNOWN
        else:
            reason = skipped.loc[(skipped["symbol"] == symbol) & (skipped["strategy"] == row["strategy"]) & (skipped["opened"] == row["day"]), "reason"]
            why = f"RealTest skipped it: {reason.iloc[0]}." if len(reason) else _NOT_KNOWN
    elif late.iloc[first]:
        late_by = int(row["late"])
        after = "a day" if abs(late_by) == 1 else "two days"
        what = f"your run {verb} {symbol} that day, the file {after} later" if late_by > 0 else f"the file {verb} {symbol} that day, your run {after} later"
        why = f"So it is with {int((paired['late'] == late_by).sum()):,} of {_count(len(paired), 'order')}: another delay before the fill." \
            if _holds(paired["late"] == late_by) else _NOT_KNOWN
    elif other_price.iloc[first]:
        what = f"the file {verb} {symbol} at {_number(row['price'])}, your run at {_number(row['price_r'])}"
        worse = (paired["side"] * apart[both] / paired["price_r"])[~late[both]] * 10_000
        place = _where_in_the_bar(pairs[other_price & ~late], data)
        why = (f"{place[0].upper()}{place[1:]}." if place else
               f"The file's fills are {abs(worse.median()):.1f} bp {'worse' if worse.median() > 0 else 'better'}, buys and sells alike: other slippage."
               if tested and _holds(worse * np.sign(worse.median()) > 0, 10) else _NOT_KNOWN)
    elif other_size.iloc[first]:
        what = f"the file {verb} {_number(row['shares_f'])} {symbol}, your run {_number(row['shares_r'])}"
        after = both & (pairs.index >= first)
        times = (shares / pairs["shares_r"])[after].median()
        fits = ((shares - times * pairs["shares_r"]).abs() <= np.maximum(0.02 * times * pairs["shares_r"], max(1, times)))[after]
        why = (f"{'All' if fits.all() else f'{fits.sum():,} of'} {_count(len(fits), 'order')} from there on are {times:.3g} times as large: other money in the account, or another size setting."
               if _holds(fits) and abs(times - 1) > 0.02 else _NOT_KNOWN)
    else:
        lower = row["profit_f"] < row["profit_r"]
        what = f"the file's {symbol} trade closes with ${abs(row['profit_r'] - row['profit_f']):,.2f} {'less' if lower else 'more'} at the same shares and prices"
        why = f"So do {int((less > 0.005).sum()):,} of {_count(len(less), 'such trade')}: other costs{'' if lower else ', or dividends that only the file counts'}."
    later = both & (pairs.index > first)
    if " times as large" not in why and (other := int((later & other_size).sum())) > 0.05 * later.sum():
        why += (" Later sizes differ because the accounts do." if _follows_the_account(pairs, shares) else
                f" Sizes differ too, in {other:,} of {_count(int(later.sum()), 'later order')}.")
    start = f"Different from the first order: on {_day(row['day'])}" if first == 0 else f"The same until {_day(row['day'])}:"
    return differs, first, f"{start} {what}. {why}"


def compare_trades(result: Any, path: str | Path, data: pd.DataFrame | None = None) -> TradeComparison:
    """Compare the trades in a CSV file with those of a finished run, and print the answer: ``print(pt.compare_trades(result, "trades.csv"))``.

    ``result`` is what ``pt.run_backtest``, ``pt.backtest_weights`` or ``pt.run_rts`` returned. The file is a trade list of RealTest or
    PhotonTest, Alpaca's account activities, or any table with a day, a symbol, buy or sell, shares and a price. With ``data``, the
    prices of the run, it can tell when a symbol's prices are missing and at which point of the day each side trades."""
    from photontest.cli_results import _book_row, _name
    from photontest.research.robust import run_facts
    from photontest.result_helpers import result_row_kind

    results = getattr(result, "results", result)
    results = [results] if isinstance(results, Mapping) else list(results or [])
    run = run_facts(results, fills=True)["fills"]
    if run.empty:
        raise ValueError("Your run made no trades, so there is nothing to compare")
    days = pd.DatetimeIndex(pd.to_datetime(list(_book_row(results)["bar_dates"]))).tz_localize(None).normalize().unique()
    file, tested, skipped, unread, last = _file_orders(path, days)
    missing = sum(unread.values())
    notes = [f"{_count(missing, 'row')} of the file could not be read ({', '.join(f'{why}: {count}' for why, count in unread.items())})."] if missing else []
    plain = lambda name: re.sub(r"[\W_]", "", str(name)).casefold()
    known = {plain(symbol): symbol for symbol in [*(data.index.unique("symbol") if data is not None else ()), *run["symbol"].unique()]}
    file["symbol"] = file["symbol"].map(lambda symbol: known.get(plain(symbol), symbol))
    ours = {plain(name): name for name in [*run["strategy"].dropna().unique(), *(_name(row) for row in results if result_row_kind(row) == "strategy")]}
    theirs = {name: ours.get(plain(name)) for name in file["strategy"].unique()}
    unnamed = {*file["symbol"], *run["symbol"]}  # the file does not say whose orders these are: one sum per symbol
    if any(theirs.values()):
        unnamed = set(file.loc[file["strategy"] == "", "symbol"])
        if lost := sorted(name for name, own in theirs.items() if name and own is None):
            notes.append(f"Left out: {', '.join(lost)} of the file, not a strategy of your run.")
            file = file[~file["strategy"].isin(lost)]
        both_have = run["strategy"].isin(set(theirs.values())) | run["symbol"].isin(unnamed)
        if lost := sorted(set(run["strategy"]) - set(run.loc[both_have, "strategy"])):
            notes.append(f"Left out: {', '.join(lost)} of your run, not in the file.")
        run = run[both_have]
    elif any(theirs):
        notes.append("The file's strategies have other names than yours: compared by symbol.")
    several = run[run["symbol"].isin(unnamed)].groupby("symbol")["strategy"].nunique()
    shared = several.index[several > 1].tolist()
    file, run, skipped = (table.assign(strategy=table["strategy"].map(lambda name: ours.get(plain(name))).mask(table["symbol"].isin(unnamed), ""))
                          for table in (file, run, skipped.assign(strategy=skipped.get("strategy", ""))))
    if not tested and len(other := file[~file["symbol"].isin(run["symbol"])]):
        names = sorted(other["symbol"].unique())
        notes.append(f"Left out: {_count(len(other), 'fill')} in {', '.join(names[:5])}{f' and {len(names) - 5} more' if len(names) > 5 else ''}, "
                     "which your run never trades.")
        file = file[file["symbol"].isin(run["symbol"])]
    start, end = max([file["day"].min(), days[0]]), min([last, days[-1]])
    pairs = _side_by_side(file, run, days)
    single = pairs["shares_f"].isna() | pairs["shares_r"].isna()
    outside = single & ~pairs["day"].between(start, end)
    older = ~outside & (pairs[["opened_f", "opened_r"]].min(axis=1) < start)
    pairs = pairs[~outside & ~older].reset_index(drop=True)
    if pairs.empty:
        raise ValueError(" ".join([f"Nothing to compare: the file has no order in your run's symbols from {_day(days[0])} to {_day(days[-1])}.", *notes]))
    pairs["basis"] = _basis(pairs, 0.001 if tested else 0.02)
    pairs["differs"], first, line = _first_difference(pairs, tested, skipped, data)
    both = pairs["shares_f"].notna() & pairs["shares_r"].notna()
    if first is None:
        line = (f"The same trades. All {_count(len(pairs), 'order')} agree in {'day, shares and price' if tested else 'day and shares'}." if not missing else
                f"No difference in the {_count(len(pairs), 'order')} that could be read.")
    if shared:
        summed = (f"Several of your strategies trade {', '.join(shared[:3])}{f' and {len(shared) - 3} more symbols' if len(shared) > 3 else ''} "
                  "and the file names none of them: only their sum was compared.")
        if first is None or pairs["symbol"].iloc[first] in shared:
            line = f"{line} {summed}"
        else:
            notes.append(summed)
    if not tested and both.any():
        worse = float((pairs["side"] * (pairs["price_f"] / pairs["basis"] / pairs["price_r"] - 1))[both].mean() * 10_000)
        notes.append("The file's fills are the run's prices on average." if abs(worse) < 0.05 else
                     f"The file's fills are {abs(worse):.1f} bp {'worse' if worse >= 0 else 'better'} than the run's on average.")
    if (moved := pairs["basis"] != 1).any():
        most = pairs.loc[(np.log(pairs["basis"])).abs().idxmax()]
        by = f"{most['basis']:.3g} times yours" if not 1 / 1.2 <= most["basis"] <= 1.2 else \
            f"{abs(most['basis'] - 1):.2%} {'higher' if most['basis'] > 1 else 'lower'}"
        notes.append(f"Prices of {', '.join(sorted(pairs.loc[moved, 'symbol'].unique())[:5])} have another split or dividend adjustment in the file, "
                     f"buys and sells alike ({most['symbol']} up to {by}): restated before comparing.")
    ran = run["day"].groupby(run["day"]).size()
    before, after = int(ran[ran.index < start].sum()), int(ran[ran.index > end].sum())
    notes.append(f"Compared from {_day(start)} to {_day(end)}: {_count(int(pairs['shares_f'].notna().sum()), 'order')} in the file, "
                 f"{int(pairs['shares_r'].notna().sum()):,} in the run."
                 + (" Your run also trades before and after these days." if before and after else " Your run also trades before the file begins."
                    if before else " Your run also trades after the file ends." if after else "")
                 + (f" {_count(int(older.sum()), 'order')} closing older positions left out." if older.any() else ""))
    return TradeComparison(line, tuple(notes), pairs, first)
