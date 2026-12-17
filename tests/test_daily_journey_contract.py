"""R11: the eight daily-journey cases, asserted as economics rather than as "it ran".

Coverage for these existed but was scattered across several files, and the public journey
itself is one symbol and one long-only strategy — so nothing exercised the journey as a
whole with long+short, both capital modes, limits, working orders, costs, delisting and
final liquidation.

`docs/reference/DAILY_JOURNEY_CONTRACT_MATRIX.md` records where each contract lives and
establishes that all eight are implemented in the engine. This file is therefore coverage
only: **no engine change belongs here**, and anything that looks like a behaviour bug gets
a failing case written and reported rather than fixed in passing.

Every run enables `accounting_audit`, which enforces `cash + Σ(side·shares·px) == equity`
per bar and raises on violation. That is the ledger-closure assertion for all cases at
once, so individual tests assert the case-specific economics on top of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

INITIAL = 1_000_000.0
# Ledger closure is enforced every bar; without this the suite would only be checking that
# runs complete, which is the weakness this file exists to remove.
AUDIT = {"accounting_audit": True}


def _panel(
    d: int = 40,
    syms: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    *,
    truncate: dict[str, int] | None = None,
) -> pd.DataFrame:
    """A deterministic multi-symbol panel.

    `truncate` maps a symbol to the bar index after which its bars go NaN, which is how a
    delisting looks to the engine: the symbol simply stops having valid closes.
    """
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    truncate = truncate or {}
    rows = []
    for s_i, sym in enumerate(syms):
        base = 50.0 + 10.0 * s_i
        cut = truncate.get(sym)
        for i, dt in enumerate(dates):
            if cut is not None and i > cut:
                rows.append((dt, sym, np.nan, np.nan, np.nan, np.nan, np.nan))
                continue
            c = base + np.sin(i / 3.0 + s_i) * 3.0 + i * 0.1
            rows.append((dt, sym, c - 0.2, c + 0.6, c - 0.6, c, 1_000_000.0))
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )


def _portfolio(res):
    """Select the portfolio-level result.

    `run_backtest` has a sharp edge worth stating: a single strategy returns a bare dict,
    while N>1 strategies return N+1 dicts — one per strategy, then the aggregate whose
    `strategy_name` is "PORTFOLIO", last. So the common `res[0] if isinstance(res, list)`
    idiom silently selects *strategy zero* for a multi-strategy run. That is how the first
    draft of this file "proved" a long/short portfolio only ever traded long.
    """
    if not isinstance(res, list):
        return res
    for entry in res:
        if isinstance(entry, dict) and entry.get("strategy_name") == "PORTFOLIO":
            return entry
    raise AssertionError(
        f"no PORTFOLIO result among {[e.get('strategy_name') for e in res]}"
    )


def _all_results(strats, df=None, **options) -> list:
    """Every result, not just the portfolio aggregate.

    Needed because the PORTFOLIO row reports `closure_status: "not_verified"` with a `None`
    residual — only the per-strategy results carry a verified closing statement.
    """
    res = run_backtest(
        strats if isinstance(strats, list) else [strats],
        _panel() if df is None else df,
        initial_capital=INITIAL,
        options={**AUDIT, **options},
    )
    return res if isinstance(res, list) else [res]


def _run(strats, df=None, **options):
    res = run_backtest(
        strats if isinstance(strats, list) else [strats],
        _panel() if df is None else df,
        initial_capital=INITIAL,
        options={**AUDIT, **options},
    )
    return _portfolio(res)


def _long(name: str = "long", **kw) -> AdvancedStrategy:
    base = dict(
        name=name,
        side="long",
        entry_setup="C > C[1]",
        exit_rule="bars_held >= 3",
        max_positions=2,
        qty_type="percent",
        quantity=0.3,
    )
    base.update(kw)
    return AdvancedStrategy(**base)


def _short(name: str = "short", **kw) -> AdvancedStrategy:
    base = dict(
        name=name,
        side="short",
        entry_setup="C < C[1]",
        exit_rule="bars_held >= 3",
        max_positions=2,
        qty_type="percent",
        quantity=0.3,
    )
    base.update(kw)
    return AdvancedStrategy(**base)


def _trades(result) -> list:
    return result.get("trades") or []


def _final_equity(result) -> float:
    """Final equity, via the one field both result shapes carry.

    A solo result exposes `portfolio_equity_curve`; the PORTFOLIO aggregate does not — it
    has `equity_curve` and `final_equity` only. Reaching for `portfolio_equity_curve`
    therefore works on one shape and raises KeyError on the other.
    """
    if result.get("final_equity") is not None:
        return float(result["final_equity"])
    return float(result["equity_curve"][-1])


# Trade records key entry/exit by BAR INDEX under `entry_date` / `exit_date` (ints, not
# timestamps). Guessing `entry_bar`/`exit_bar` yields None for every trade, which reads as
# "position never closed" and produces confidently wrong assertions.
def _entry_bar(trade) -> int | None:
    v = trade.get("entry_date")
    return None if v is None else int(v)


def _exit_bar(trade) -> int | None:
    v = trade.get("exit_date")
    return None if v is None else int(v)


def _closure(result) -> dict:
    summary = result.get("account_summary")
    return summary if isinstance(summary, dict) else {}


# ---------------------------------------------------------------- case 1: long and short


def test_long_and_short_both_trade_and_the_ledger_closes() -> None:
    result = _run([_long(), _short()])
    trades = _trades(result)
    sides = {str(t.get("side", "")).lower() for t in trades}

    assert trades, "journey produced no trades"
    # Both directions must actually transact; a run where the short never fires would
    # silently reduce this to the long-only case the public journey already covers.
    assert {"long", "short"} <= sides, f"expected both sides, saw {sides}"
    assert np.isfinite(_final_equity(result))


def test_the_account_closes_with_a_zero_residual_when_liquidated() -> None:
    """The ledger-closure assertion the contract matrix promises, made unconditionally.

    Took three attempts, each corrected by measurement rather than assumption. First I wrote
    `if closure_status == "closed": assert residual == 0` against the PORTFOLIO row of an
    un-liquidated run — which reports `not_verified`, so the guard never fired and the
    assertion asserted nothing. Then I assumed per-strategy rows carried the verified
    statement; they carry no `account_summary` at all. What is actually true: closure is
    verified on the PORTFOLIO row, and only once the book is flat, so `liquidate_on_end` is
    what makes the claim checkable.
    """
    liquidated = _run([_long(), _short()], liquidate_on_end=True)
    closure = _closure(liquidated)

    assert closure, "no account_summary on the portfolio result"
    assert closure["closure_status"] == "closed", closure
    assert closure["closure_residual"] == pytest.approx(0.0, abs=1e-6), closure
    # The residual is only meaningful if the account actually held something.
    assert closure["net_pnl"] != 0.0, "nothing traded, so closure proves little"
    assert closure["position_mark_value"] == pytest.approx(0.0, abs=1e-6), (
        "liquidated account still marks open exposure"
    )


def test_an_unliquidated_account_reports_closure_as_unverified() -> None:
    """The complement, so the test above is known to depend on liquidation.

    Recorded as behaviour rather than worked around: leaving exposure open does not produce a
    verified closing statement, so a caller must not read `closure_residual` as an
    attribution check on a run that ends mid-position.
    """
    open_book = _run([_long(), _short()], liquidate_on_end=False)
    closure = _closure(open_book)

    assert closure.get("closure_status") == "not_verified", closure
    assert closure.get("closure_residual") is None, closure


# ------------------------------------------------------- cases 2 and 3: capital modes


def test_shared_and_independent_capital_are_distinguishable() -> None:
    """Both modes must run and close their ledgers, and they must not be the same run.

    Asserting only that each completes would pass even if `shared_cash` were ignored, so
    this compares them: with one pool versus a book per strategy, a size read from `Cash`
    (the account's, or the strategy's own) cannot give identical equity paths. Since CASH-9
    (owner 2026-10-02, RealTest) a strategy's own book no longer clips its long entries (the
    account's cash does), so the comparison reads the books through `Cash`.
    """
    strats = [_long("a"), _long("b", entry_setup="C > C[2]", qty_type="shares",
                                quantity_expr="0.3 * Cash / C")]
    shared = _run(strats, shared_cash=True)
    independent = _run(strats, shared_cash=False)

    assert np.isfinite(_final_equity(shared))
    assert np.isfinite(_final_equity(independent))
    assert _trades(shared) and _trades(independent)
    assert _final_equity(shared) != pytest.approx(_final_equity(independent), rel=1e-12), (
        "shared_cash appears to have no effect; the two capital modes produced an "
        "identical equity path"
    )


# ------------------------------------------------------ case 4: ranking and limits


@pytest.mark.parametrize("cap", [1, 2])
def test_max_positions_is_never_exceeded(cap: int) -> None:
    """The cap must bind concurrently, not just in total.

    Counting trades would not catch a broken cap, since a strategy can legitimately take
    many positions over time. This reconstructs concurrency from entry/exit bars.
    """
    result = _run(_long(max_positions=cap, quantity=0.2))
    trades = _trades(result)
    assert trades

    # Sweep the open/close events; the running count is the concurrent position count.
    # Exits are applied before entries at the same bar, so a slot freed on bar N can be
    # refilled on bar N without counting as a breach.
    events: list[tuple[int, int]] = []
    for t in trades:
        entry = _entry_bar(t)
        exit_ = _exit_bar(t)
        if entry is None:
            continue
        events.append((entry, +1))
        if exit_ is not None:
            events.append((exit_, -1))
    events.sort(key=lambda e: (e[0], e[1]))
    assert events, "no entry/exit bars recorded; the trade schema changed"

    concurrent = 0
    peak = 0
    for _bar, delta in events:
        concurrent += delta
        peak = max(peak, concurrent)

    assert peak <= cap, f"max_positions={cap} breached; peak concurrent was {peak}"


# ---------------------------------------------------------------- case 5: working orders


def test_working_limit_entries_only_fill_at_or_below_their_price() -> None:
    """A working order must not fill at a price the venue would never have given.

    The first version of this test read `entry_limit_price` off the trade — a field the
    public trade record does not carry (`photontest/engine/results.py`) — so its `continue`
    fired on every trade and it asserted nothing while appearing to pass. The limit is
    therefore recomputed here from the panel the engine was given.
    """
    multiplier = 1.01
    panel = _panel()
    result = _run(
        _long(entry_limit=f"C[1] * {multiplier}", exit_rule="bars_held >= 2"), panel
    )
    trades = _trades(result)

    assert trades, "no limit entries filled, so this proves nothing about limit handling"
    assert {t.get("entry_kind") for t in trades} == {"limit"}, (
        "expected limit entries; the order kind was not recorded as limit"
    )

    closes = panel["C"]
    for t in trades:
        entry = _entry_bar(t)
        assert entry is not None and entry >= 1
        prior_close = float(closes.xs(t["symbol"], level=1).iloc[entry - 1])
        limit = prior_close * multiplier
        # 1e-6 for the float32 carry, as elsewhere in this file.
        assert float(t["entry_price"]) <= limit * (1 + 1e-6), (
            f"limit entry on {t['symbol']} filled at {t['entry_price']} above its "
            f"limit {limit}"
        )


# ------------------------------------------------------------------------ case 6: costs


def test_costs_reduce_pnl_and_are_charged_on_both_sides() -> None:
    """Costs must move the result in the correct direction and by a bounded amount.

    Asserting merely that the numbers differ would pass if costs were credited rather than
    charged, so this pins the sign.
    """
    strat = _long()
    free = _run(strat)
    costed = _run(strat, slippage_bps=10.0, fee_bps=5.0)

    assert _trades(free) and _trades(costed)
    assert _final_equity(costed) < _final_equity(free), (
        "adding slippage and fees did not reduce final equity"
    )
    # Lower equity alone would pass if only entries were charged, so both legs are checked
    # explicitly. That needs a cost model with PER-LEG fields: `fee_bps` above is folded into
    # a single `slippage` figure per trade, whereas `commission_fixed` books
    # `entry_commission` and `exit_commission` separately.
    per_leg = _run(strat, fee_model="commission", commission_fixed=1.0)
    both_sides = [
        t for t in _trades(per_leg)
        if float(t.get("entry_commission") or 0.0) > 0.0
        and float(t.get("exit_commission") or 0.0) > 0.0
    ]
    assert both_sides, (
        "no trade paid commission on BOTH entry and exit; one-sided charging would still "
        "have reduced final equity and passed the check above"
    )
    assert _final_equity(per_leg) < _final_equity(free), (
        "per-leg commission did not reduce final equity"
    )
    # Sanity bound: 15bps on a 30%-of-equity position cannot plausibly cost half the book.
    erosion = (_final_equity(free) - _final_equity(costed)) / INITIAL
    assert 0.0 < erosion < 0.5, f"implausible cost erosion of {erosion:.4f} of capital"


# ---------------------------------------------- case 7: missing / delisted held position


def test_delisted_held_position_raises_under_the_default_strict_mode() -> None:
    """An invalid interior mark still fails closed after E5 (094ea761).

    This is the case both reviews got wrong, and it is the one where a regression is
    invisible: without the guard, `np.nansum` turns the NaN mark into 0 and the position
    silently vanishes from equity instead of erroring.
    """
    panel = _panel()
    # Keep later finite rows so bar 12 is an interior data hole, not E5's
    # intentional terminal-symbol settlement case.
    poison_bar = 12
    ccc_bar = panel.index.get_level_values(0).unique()[poison_bar]
    panel.loc[(ccc_bar, "CCC"), "C"] = np.nan  # G4: a partly missing bar; a wholly missing one is a gap
    held_through_delisting = _long(
        entry_setup="C > C[1]", exit_rule="bars_held >= 500", max_positions=3, quantity=0.2
    )

    # No data_validation_mode here on purpose: the point is that the DEFAULT fails closed.
    # Passing "strict" explicitly, as the first version did, would let a default regression
    # sail through the test named after it.
    # G4: the bar keeps its O/H/L (a wholly missing bar is a gap that carries the last close), so the
    # default strict boundary rejects the partly missing row before the engine (was: NonFiniteCloseViolation
    # on the wholly missing bar inside the engine)
    with pytest.raises(ValueError, match="partial OHLC rows"):
        run_backtest(
            [held_through_delisting],
            panel,
            initial_capital=INITIAL,
            options={**AUDIT},
        )


def test_delisted_held_position_warn_mode_falls_back_instead_of_vanishing() -> None:
    """Warn on an interior bad mark: the held position keeps its last executable close (19add48ef, as the
    Rust core), exactly as over a wholly missing bar (a gap), and the bad row is a counted warning."""
    panel = _panel()
    poison_bar = 12
    ccc_bar = panel.index.get_level_values(0).unique()[poison_bar]

    def run(frame):
        return _portfolio(
            run_backtest(
                [
                    _long(
                        entry_setup="C > C[1]",
                        exit_rule="bars_held >= 500",
                        max_positions=3,
                        quantity=0.2,
                    )
                ],
                frame,
                initial_capital=INITIAL,
                options={**AUDIT, "data_validation_mode": "warn"},
            )
        )

    poisoned = panel.copy()
    poisoned.loc[(ccc_bar, "CCC"), "C"] = np.nan  # G4: a partly missing bar; a wholly missing one is a gap
    gap = panel.copy()
    gap.loc[(ccc_bar, "CCC"), ["O", "H", "L", "C"]] = np.nan
    result = run(poisoned)

    curve = result["portfolio_equity_curve"]
    assert curve and all(np.isfinite(curve)), "warn mode left a non-finite equity curve"
    # A position that silently vanished would leave equity lower than the gap run, which carries its mark.
    assert curve == run(gap)["portfolio_equity_curve"]
    assert curve[poison_bar] != run(panel)["portfolio_equity_curve"][poison_bar]  # CCC is held there

    # The bad row must be surfaced, not silent.
    events = result.get("warning_events") or []
    handlers = {str(e.get("handler", "")) for e in events if isinstance(e, dict)}
    assert "dataframe_ohlc_validation" in handlers, (
        f"warn mode did not surface the malformed row; saw {sorted(handlers)}"
    )


def test_unknown_symbol_end_is_held_at_its_last_good_price_until_the_test_ends() -> None:
    """Q5: an unknown ending is held at its last finite close (was: settled at that close on its
    last bar, E5 094ea761); 1d: after 5 sessions without a bar it closes there (data_ended)."""
    panel = _panel(truncate={"CCC": 12})
    with pytest.warns(UserWarning, match="CCC: data ended early"):
        result = _portfolio(
            run_backtest(
                [
                    _long(
                        entry_setup="C > C[1]",
                        exit_rule="bars_held >= 500",
                        max_positions=3,
                        quantity=0.2,
                    )
                ],
                panel,
                initial_capital=INITIAL,
                options={**AUDIT, "liquidate_on_end": True},
            )
        )

    curve = result["portfolio_equity_curve"]
    assert curve and all(np.isfinite(curve))
    ccc = [t for t in _trades(result) if t.get("symbol") == "CCC"]
    assert ccc, "CCC never traded, so symbol-end liquidation is untested here"

    # Pin the exit PRICE, not merely that an exit happened. "It closed somehow" would pass
    # even if the engine liquidated at a stale or fabricated mark, which is the failure this
    # mechanism exists to prevent.
    last_good_close = float(panel.loc[(panel.index.get_level_values(1) == "CCC")]["C"].dropna().iloc[-1])
    for t in ccc:
        # 1d: CCC's last bar is 12; rows 13-17 are its 5 sessions without a bar (was: held to eod on row 39)
        assert _exit_bar(t) == 17, f"CCC was not closed after 5 sessions without a bar: {_exit_bar(t)}"
        assert t.get("exit_kind") == "data_ended", t
        # Float32 engine carry makes 1e-6 the appropriate source-panel tolerance.
        assert float(t["exit_price"]) == pytest.approx(last_good_close, rel=1e-6), (
            f"symbol-end exit priced at {t['exit_price']}, not the last good close "
            f"{last_good_close}"
        )
    events = result.get("warning_events") or []
    handlers = {str(e.get("handler", "")) for e in events if isinstance(e, dict)}
    assert "symbol_data_end" in handlers, f"missing E5 warning; saw {sorted(handlers)}"
    assert "held_position_nonfinite_close" not in handlers, handlers


# ------------------------------------------------------------- case 8: final liquidation


def test_final_liquidation_closes_the_account() -> None:
    """Liquidation must close the ledger, which is not the same as changing equity.

    Flattening at the final close converts a mark into cash at that same price, so final
    equity is unchanged by construction. The observable is the account's own closure
    contract, and asserting on equity instead is how the first draft of this test managed
    to claim `liquidate_on_end` had no effect.
    """
    result = _run(_long(exit_rule="bars_held >= 500"), liquidate_on_end=True)
    trades = _trades(result)
    closure = _closure(result)

    assert trades, "nothing traded, so final liquidation proves nothing"
    assert closure.get("closure_status") == "closed", closure
    assert closure.get("closure_residual") == pytest.approx(0.0, abs=1e-6), closure
    # An exit rule of 500 bars over a 40-bar panel means nothing closes on its own, so
    # every closed position is attributable to liquidate_on_end.
    unclosed = [t for t in trades if _exit_bar(t) is None]
    assert not unclosed, f"{len(unclosed)} position(s) still open after final liquidation"


def test_without_final_liquidation_the_account_is_not_closed() -> None:
    """The complement, so the test above is known to be testing the flag.

    Equity is identical between the two runs — that is correct, not a bug — so the flag's
    effect shows up only in closure state and in whether exposure remains open.
    """
    held = _run(_long(exit_rule="bars_held >= 500"), liquidate_on_end=False)
    liquidated = _run(_long(exit_rule="bars_held >= 500"), liquidate_on_end=True)

    assert _trades(liquidated), "liquidated run produced no trades"
    assert _closure(held).get("closure_status") != "closed", (
        "an unliquidated run reported a closed account, so liquidate_on_end is untested"
    )
    assert _closure(liquidated).get("closure_status") == "closed"
    # Equity being unchanged is the expected economics of flattening at the final close.
    assert _final_equity(held) == pytest.approx(_final_equity(liquidated), rel=1e-9)
