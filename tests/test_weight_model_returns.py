"""The model return that the volatility and drawdown blocks read: the shares a book holds, counted at the close they are
decided at, over the night and the day. It is the account's own return in every slot; and books that trade at the close
keep the curves they had before it was one function."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import tree as t
from photontest.causal_check import CausalCheckError
from photontest.engine.run import run_backtest
from photontest.shared_cache import SharedDataCache

pytest.importorskip("photon_rust_core")
DAILY = ("close_to_close", "overnight", "day")


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: a user names no core."""


def _bars(prices: dict) -> pd.DataFrame:
    """{symbol: (opens, closes)} as a frame; a missing close is a day without a bar."""
    parts = []
    for symbol, (open_, close) in prices.items():
        index = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=len(close)), [symbol]], names=["date", "symbol"])
        parts.append(pd.DataFrame({"O": open_, "H": np.fmax(open_, close), "L": np.fmin(open_, close), "C": close, "V": 1e6},
                                  index=index, dtype=float).dropna())
    return pd.concat(parts).sort_index()


def _market(seed: int, n: int = 600) -> pd.DataFrame:
    """Three made-up symbols with large gaps at the open."""
    rng, prices = np.random.default_rng(seed), {}
    for symbol in ("A", "B", "C"):
        gap, day = np.exp(rng.normal(0, 0.012, n)), np.exp(rng.normal(2e-4, 0.015, n))
        gap[0] = 1.0
        close = 100 * np.cumprod(gap * day)
        prices[symbol] = (np.r_[100.0, close[:-1]] * gap, close)
    return _bars(prices)


def trend(bars, lookback=20):
    return (bars.C > bars.C.rolling(lookback).mean()) / 3


def _node(slot, *overlays, name="n", lookbacks=(20,), weight=1.0, **combine):
    return t.node(name, *(t.leaf(lambda bars, n=n: trend(bars, n), warmup=20) for n in lookbacks), slot=slot, weight=weight,
                  overlays=list(overlays), **combine)


def _run(book, frame, **options):
    row = run_backtest(pt.weights("Core", book), SharedDataCache.from_df(frame, dtype="float64"), 1e6, options)
    assert row["core_path"] == "rust"
    return row, np.asarray(row["equity_curve"], dtype=float)


def _model_and_account(book_of, frame, **options):
    """The model return an overlay reads, and the account's own return, per row (parts of a share, no costs)."""
    seen = {}

    def on_node(weights, returns, bars):
        seen["model"] = returns.to_numpy()
        return weights

    def on_book(slots, bars, returns):
        seen["model"] = returns.to_numpy()
        return slots

    _row, curve = _run(book_of(t.overlay(on_node), on_book), frame, qty_lot_size=1e-9,
                       enable_leverage=True, max_leverage=2, **options)
    return seen["model"], np.r_[0.0, curve[1:] / curve[:-1] - 1]


@pytest.mark.parametrize("slot", [*DAILY, "next_open"])
def test_the_model_return_of_a_part_is_the_accounts(slot):
    model, account = _model_and_account(lambda on_node, _on_book: t.book(_node(slot, on_node)), _market(1))
    assert np.abs(account).max() > 0.01
    np.testing.assert_allclose(model[40:], account[40:], atol=1e-10)


@pytest.mark.parametrize("slots", [("close_to_close",), DAILY, ("next_open", "next_open")], ids=["close", "three", "next open"])
def test_the_model_return_of_a_whole_book_is_the_accounts(slots):
    def book(_on_node, on_book):
        return t.book(*(_node(slot, name=f"n{i}", lookbacks=(20 - 5 * i,), weight=0.5) for i, slot in enumerate(slots)),
                      event_overlays=[on_book])

    model, account = _model_and_account(book, _market(2))
    np.testing.assert_allclose(model[40:], account[40:], atol=1e-10)


def test_by_hand_the_shares_are_counted_at_the_close_they_are_decided_at():
    """All of the account through 100, 110 at the open, 121 at the close: 21 %, not 10 % and 10 %. Half of it decided at
    100, bought at 110: 5 shares per 1,000, so 5.5 % at a close of 121."""
    frame = _bars({"X": ([100, 100, 110, 121], [100, 100, 121, 121])})

    def hold(size):
        return t.leaf(lambda bars: bars.C * 0 + size)

    whole, _ = _model_and_account(lambda _n, on_book: t.book(t.node("n", hold(1.0), slot="close_to_close"),
                                                             event_overlays=[on_book]), frame)
    assert whole[2] == pytest.approx(0.21)

    def late(bars):
        return pd.DataFrame({"X": [0, 0.5, 0.5, 0.5]}, index=bars.C.index)

    for slot in ("day", "next_open"):
        half, _ = _model_and_account(lambda on_node, _b: t.book(t.node("n", t.leaf(late), slot=slot, overlays=[on_node])), frame)
        assert half[2] == pytest.approx(0.055)


def test_by_hand_a_volatility_target_over_a_close_to_close_book():
    """10,000 in cash, returns of 0 and 21 % (100, open 110, close 121), target 50 % over two days: a volatility of 0.21 /
    sqrt(2) * sqrt(252) = 235.7 %, so 21.2 % of the account at 121 is 17 shares. With 20 % (10 % and 10 %) it would be 18."""
    frame = _bars({"X": ([100, 100, 100, 110], [100, 100, 100, 121])})
    book = t.book(t.node("n", t.leaf(lambda bars: bars.C * 0 + 1.0), slot="close_to_close"),
                  event_overlays=[t.vol_target(0.50, 2)])
    row = run_backtest(pt.weights("Core", book), SharedDataCache.from_df(frame, dtype="float64"), 10_000, {})
    (fill,) = row["target"]["external_fills"]
    assert (fill["bar_index"], fill["execution_boundary"], fill["signed_quantity"]) == (3, "this_close", 17)


def _with_gaps(kind: str, seed: int) -> tuple[pd.DataFrame, dict]:
    """``crypto``: two stocks beside a coin that trades at weekends; ``holes``: up to three days missing here and there, and
    A halted for 13 days; ``ends``: stocks beside a coin, one of which ends; ``hours``: a stock's hours beside a coin's, A
    halted for eight days. With the run options."""
    rng, hours = np.random.default_rng(seed), kind == "hours"
    grid = pd.date_range("2024-01-01", periods=24 * 30 if hours else 200, freq="h" if hours else "D")
    stock = grid.day_of_week < 5
    if hours:
        stock &= (grid.hour >= 10) & (grid.hour < 17)
    parts = []
    for symbol, volatile in (("A", 0.012), ("B", 0.012), ("COIN", 0.03)):
        there = np.ones(len(grid), dtype=bool) if symbol == "COIN" and kind != "holes" else np.array(stock)
        if kind == "holes":
            for row in np.flatnonzero(rng.random(len(grid)) < 0.03):
                there[row:row + rng.integers(1, 4)] = False
        if symbol == "A" and kind in ("holes", "ends"):
            there[100:113 if kind == "holes" else None] = False
        if symbol == "A" and hours:  # eight days, past the five after which the account closes a holding
            there[24 * 14:24 * 22] = False
        n = int(there.sum())
        gap, day = np.exp(rng.normal(0, 0.006, n)), np.exp(rng.normal(0, volatile / (4 if hours else 1), n))
        gap[0] = 1.0
        close = 100 * np.cumprod(gap * day)
        open_ = np.r_[100.0, close[:-1]] * gap
        parts.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close), "L": np.minimum(open_, close), "C": close, "V": 1e6},
                                  index=pd.MultiIndex.from_product([grid[there], [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index(), {"timeframe": "1h"} if hours else {}


def short_trend(bars, lookback=10):
    return (bars.C > bars.C.rolling(lookback, min_periods=3).mean()).astype(float).where(bars.C.notna()) / 3


def _gap_node(slot, *overlays, name="n", lookback=10, weight=1.0):
    return t.node(name, t.leaf(short_trend, lookback=lookback, warmup=10), slot=slot, weight=weight, overlays=list(overlays))


@pytest.mark.parametrize("kind", ["crypto", "holes", "ends", "hours"])
@pytest.mark.parametrize("slots", [("close_to_close",), ("overnight",), DAILY, ("next_open",)],
                         ids=["close", "overnight", "three", "next open"])
def test_over_a_missing_bar_the_model_return_is_the_accounts(kind, slots):
    """A symbol keeps what it held after its last trade and earns the whole move once, when its price comes back; after
    five days without a bar, or when it has ended, nothing."""
    if kind == "hours" and "overnight" in slots:
        pytest.skip("overnight and day are for daily bars")
    for seed in range(3):
        frame, options = _with_gaps(kind, seed)
        model, account = _model_and_account(
            lambda _n, on_book: t.book(*(_gap_node(slot, name=f"n{i}", lookback=10 - 2 * i, weight=1 / len(slots))
                                         for i, slot in enumerate(slots)), event_overlays=[on_book]), frame, **options)
        np.testing.assert_allclose(model[15:], account[15:], atol=1e-10)
        assert np.abs(account).max() > 0.005


@pytest.mark.parametrize("slot", ["close_to_close", "next_open"])
def test_the_ladder_follows_the_accounts_drawdown_over_missing_bars(slot):
    frame, _options = _with_gaps("crypto", 5)
    sized, plain = (t.book(_gap_node(slot), event_overlays=overlays) for overlays in ([t.drawdown_ladder([0.03], [0.5])], []))
    _row, curve = _run(sized, frame, qty_lot_size=1e-9)
    wide = SimpleNamespace(**{key: table.unstack() for key, table in frame.items()})
    key = "book_open" if slot == "next_open" else "book_close"
    weights, whole = (t.column(book)(wide)[key].sum(axis=1).to_numpy() for book in (sized, plain))
    down = 1 - curve / np.maximum.accumulate(curve) >= 0.03
    held = whole > 0
    assert 5 < down[held].sum() < held.sum() - 5
    np.testing.assert_allclose((weights[held] / whole[held])[15:], np.where(down[held], 0.5, 1.0)[15:])


def test_by_hand_a_loss_over_a_missing_day():
    """Half in X at 100, a day without a bar, then an open at 90 and a close at 80: 10 % of the account on that day."""
    nan = float("nan")
    frame = _bars({"X": ([100] * 6 + [nan, 90, 80], [100] * 6 + [nan, 80, 80]), "Y": ([50] * 9, [50] * 9)})

    def half(bars):
        return pd.DataFrame({"X": 0.5}, index=bars.C.index)

    for slot, loss in (("close_to_close", -0.1), ("overnight", -0.1), ("day", 0.0), ("next_open", -0.1)):
        model, account = _model_and_account(lambda on_node, _b: t.book(t.node("n", t.leaf(half), slot=slot, overlays=[on_node])),
                                            frame)
        assert model.tolist() == pytest.approx([0] * 7 + [loss, 0]) and account.tolist() == pytest.approx(model.tolist())


@pytest.mark.parametrize("kind", ["crypto", "holes"])
def test_missing_bars_give_no_false_alarm_and_a_short_warm_up_still_shows(kind):
    for seed in range(4):
        for slot in ("close_to_close", "next_open"):
            book = t.book(_gap_node(slot), event_overlays=[t.vol_target(0.05, 5)])
            assert "look-ahead check passed" in pt.summary(_run(book, _with_gaps(kind, seed)[0], check_columns=True)[0])

    def from_start(bars):
        return (bars.C > bars.C.iloc[:10].mean()) / 3

    with pytest.raises(CausalCheckError, match="short-history test"):
        for seed in range(4):
            _run(t.book(t.node("n", t.leaf(from_start, warmup=10), slot="close_to_close")), _with_gaps(kind, seed)[0], check_columns=True)


@pytest.mark.parametrize("missing, kept", [(4, True), (5, False)])
def test_by_hand_a_gap_of_four_and_of_five_days_long_short_and_in_mixed_slots(missing, kept):
    """100 before the gap, 80 after it: a holding counts once over four missing days and is closed at 100 after five."""
    nan = float("nan")
    prices = [100] * 6 + [nan] * missing + [80, 80]
    frame = _bars({"X": (prices, prices), "Y": ([50] * len(prices), [50] * len(prices))})

    def hold(size):
        return t.leaf(lambda bars: pd.DataFrame({"X": size}, index=bars.C.index))

    def one(slot, size):
        return lambda _n, on_book: t.book(t.node("n", hold(size), slot=slot), event_overlays=[on_book])

    def mixed(_n, on_book):  # 0.3 through, 0.2 over the night, 0.4 by day: 0.5 is held over the gap
        return t.book(*(t.node(name, hold(size), slot=slot) for name, slot, size in zip("abc", DAILY, (0.3, 0.2, 0.4))),
                      event_overlays=[on_book])

    for book, held in ((one("close_to_close", 0.5), 0.5), (one("close_to_close", -0.5), -0.5), (one("overnight", -0.5), -0.5),
                       (one("next_open", 0.5), 0.5), (one("next_open", -0.5), -0.5), (one("day", -0.5), 0.0), (mixed, 0.5)):
        model, account = _model_and_account(book, frame)
        expected = [0.0] * (6 + missing) + [-0.2 * held if kept else 0.0, 0.0]
        assert model.tolist() == pytest.approx(expected) and account.tolist() == pytest.approx(expected)


@pytest.mark.parametrize("missing, moved", [(5, -0.1), (6, 0.0)])
def test_a_later_bar_of_the_day_never_changes_an_earlier_return(missing, moved):
    """Hourly bars, one row a day: 100, then days without a bar, then 80. The account closes the holding when a sixth day
    begins without one; a second row on the day of the return changes nothing before it."""
    days = pd.bdate_range("2024-01-01", periods=8 + missing) + pd.Timedelta(hours=10)
    back = len(days) - 1
    rows = [(day, "Y", 50.0) for day in days] + [(day, "X", 100.0) for day in days[:7]] + [(days[back], "X", 80.0)]
    later = [(days[back] + pd.Timedelta(hours=1), symbol, price) for symbol, price in (("X", 80.0), ("Y", 50.0))]

    def returns(rows):
        table = pd.DataFrame(rows, columns=["date", "symbol", "C"]).set_index(["date", "symbol"]).sort_index()
        frame = pd.DataFrame({key: table["C"] for key in "OHLC"} | {"V": 1e6})
        half = t.leaf(lambda bars: pd.DataFrame({"X": 0.5}, index=bars.C.index))
        return _model_and_account(lambda on_node, _b: t.book(t.node("n", half, slot="close_to_close", overlays=[on_node])), frame,
                                  timeframe="1h")

    for given in (rows, rows + later):
        model, account = returns(given)
        assert model[:back + 1].tolist() == pytest.approx([0.0] * back + [moved])
        assert account.tolist() == pytest.approx(model.tolist())


def test_a_decision_on_a_day_without_a_bar_earns_nothing():
    nan = float("nan")
    frame = _bars({"X": ([100, 100, 100, nan, 100, 110], [100, 100, 100, nan, 110, 110]), "Y": ([50] * 6, [50] * 6)})

    def buys(bars):
        return pd.DataFrame({"X": [0, 0, 0, 0.5, 0.5, 0.5]}, index=bars.C.index)

    for slot in ("day", "next_open"):
        model, account = _model_and_account(lambda on_node, _b: t.book(t.node("n", t.leaf(buys), slot=slot, overlays=[on_node])),
                                            frame)
        assert model.tolist() == account.tolist() == [0.0] * 6


def test_the_ladder_keeps_the_older_size_over_the_night():
    """``next_open``: a fall of 10 % by day cuts the book to a half at that close, but it is held whole until the next open.
    So the night's 10 % count in full, on the shares held: 19 % down in all, which is past the second step."""
    frame = _bars({"X": ([100, 100, 100, 81, 81], [100, 100, 90, 81, 81])})
    fn = t.column(t.book(t.node("n", t.leaf(lambda bars: bars.C * 0 + 1.0), slot="next_open"),
                         event_overlays=[t.drawdown_ladder([0.08, 0.18], [0.5, 0.2])]))
    out = fn(SimpleNamespace(**{key: table.unstack() for key, table in frame.items()}))["book_open"]["X"]
    assert out.tolist() == [1.0, 1.0, 0.5, 0.2, 0.2]


@pytest.mark.parametrize("seed", range(4))
def test_a_next_open_book_with_a_short_volatility_window_passes_the_look_ahead_check(seed):
    for book in (t.book(_node("next_open", t.vol_target(0.03, 5))),
                 t.book(_node("next_open"), event_overlays=[t.vol_target(0.03, 5)])):
        assert "look-ahead check passed" in pt.summary(_run(book, _market(seed, 160), check_columns=True)[0])


#: Books that trade at the close, and books without a block that reads their return: (fills, shares traded, end equity)
#: on ``_market(1)`` and ``_market(2)``, from the version before the model return was one function.
KEPT = {
    "close": [(922, 873833.0, 1168797.196978), (980, 804210.0, 987559.456934)],
    "close, vol_target": [(875, 400681.0, 1089273.17968), (935, 415556.0, 994200.429453)],
    "close, drawdown_brake": [(513, 243962.0, 998202.133495), (535, 197949.0, 1026209.31539)],
    "close, vol_ratio and rebalance": [(49, 141898.0, 1083169.629253), (54, 143050.0, 1151668.876762)],
    "close, inverse_vol": [(1195, 1404617.0, 1029341.550658), (1212, 1149318.0, 931077.924367)],
    "overnight, vol_target": [(1577, 3749656.0, 1054309.848183), (1701, 3200934.0, 871136.836223)],
    "three slots": [(930, 1954336.0, 1313680.179947), (988, 1490338.0, 942314.748587)],
    "three slots, hedge and cap": [(1075, 1401471.0, 1300548.829525), (1153, 1449567.0, 1310915.153905)],
}


def _kept_books() -> dict:
    three = [_node(slot, name=name) for name, slot in zip("abc", DAILY)]
    return {
        "close": t.book(_node("close_to_close")),
        "close, vol_target": t.book(_node("close_to_close", t.vol_target(0.05, 20))),
        "close, drawdown_brake": t.book(_node("close_to_close", t.drawdown_brake(0.05, 0.3))),
        "close, vol_ratio and rebalance": t.book(_node("close_to_close", t.vol_ratio(10, 60), t.rebalance("month_end"))),
        "close, inverse_vol": t.book(_node("close_to_close", lookbacks=(20, 5), combine=t.inverse_vol(20))),
        "overnight, vol_target": t.book(_node("overnight", t.vol_target(0.05, 20))),
        "three slots": t.book(*three),
        "three slots, hedge and cap": t.book(*three, event_overlays=[t.hedge("A", 20), t.interval_cap(1, 1)]),
    }


@pytest.mark.parametrize("name", _kept_books())
def test_books_that_trade_at_the_close_keep_their_curves(name):
    assert _measured(name) == [(fills, shares, pytest.approx(end, rel=1e-10)) for fills, shares, end in KEPT[name]]


def _measured(name):
    out = []
    for seed in (1, 2):
        row, curve = _run(_kept_books()[name], _market(seed), enable_leverage=True, max_leverage=4)
        fills = row["target"]["external_fills"]
        out.append((len(fills), sum(abs(fill["signed_quantity"]) for fill in fills), curve[-1]))
    return out
