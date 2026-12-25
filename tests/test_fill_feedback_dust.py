"""Fill feedback whose quantity is a float leftover opens no position.

Netting can report a tiny fill because the second order receives the total
less the first order. Treat a fill below the dust fraction of the model's
position size as a missed entry."""
from __future__ import annotations

from tests.test_step_inputs import (_bar_fills, _book_after, _digest, _entry_key, _mid_trade, _simulate,
                                    _small_book)

LINK_DUST = 3.552713678800501e-15


def _short_fractional_book():
    strategies, frame, options = _small_book()
    strategies[1].quantity = 19.8359  # a fractional crypto-sized short entry
    return strategies, frame, options


def test_a_dust_entry_fill_leaves_the_model_flat_like_a_missed_entry() -> None:
    strategies, frame, options = _short_fractional_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "pop")
    j, target = int(record["symbol_idx"]), int(record["entry_date"])
    key = _entry_key(portfolio, si, record)
    dust = dict(options, fill_corrections=_bar_fills(base, portfolio, target, **{key: LINK_DUST}))
    missed = dict(options, fill_corrections=_bar_fills(base, portfolio, target, **{key: 0.0}))
    after = _book_after(strategies, frame, dust, target + 1)
    assert not bool(after["active"][si, j]) and float(after["shares"][si, j]) == 0.0
    _, dusted, _ = _simulate(strategies, frame, dust)
    _, zeroed, _ = _simulate(strategies, frame, missed)
    assert _digest(dusted) == _digest(zeroed)
    assert not any(abs(float(r["shares"])) < 1e-6 for records in dusted.trades for r in records)


def test_a_real_partial_fill_still_counts() -> None:
    strategies, frame, options = _short_fractional_book()
    _, base, portfolio = _simulate(strategies, frame, options)
    si, record = _mid_trade(base, portfolio, "pop")
    j, target = int(record["symbol_idx"]), int(record["entry_date"])
    fills = _bar_fills(base, portfolio, target, **{_entry_key(portfolio, si, record): 0.001})
    after = _book_after(strategies, frame, dict(options, fill_corrections=fills), target + 1)
    assert float(after["shares"][si, j]) == 0.001


def test_a_dust_deferred_entry_adopts_nothing() -> None:
    import pandas as pd

    from photontest.engine.step_inputs import order_key
    from tests.test_step_inputs import _flip_book

    strategies, frame, options = _flip_book()
    strategies = strategies[:1]
    dates = pd.DatetimeIndex(sorted(set(frame.index.get_level_values(0))))
    original, good = dates[6], dates[8]
    frame = frame[frame.index.get_level_values(0) <= dates[12]].copy()
    frame = frame[~((frame.index.get_level_values(0) == original) & (frame.index.get_level_values(1) == "XXX"))]
    options = dict(options, rt_source_lifecycle=True, liquidate_on_end=False)
    missed = {"order_key": order_key("trend", "XXX", original, "entry", "buy", "market"),
              "filled_quantity": 0., "average_fill_price": None}
    deferred = dict(order_key=order_key("trend", "XXX", good, "entry", "buy", "market"),
                    filled_quantity=LINK_DUST, average_fill_price=None, deferred_entry_ts=original)
    _, dusted, portfolio = _simulate(strategies, frame, dict(options, fill_corrections=(missed, deferred)))
    _, plain, _ = _simulate(strategies, frame, dict(options, fill_corrections=(missed,)))
    assert not dusted.active[0, portfolio.symbols.index("XXX")]
    assert _digest(dusted) == _digest(plain)
