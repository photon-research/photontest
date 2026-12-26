"""Target owners of a weights book on the Rust core: column reads on partial history (a late listing, a dropout),
trackers in their own batches, universe membership, and the open decision's independence of its execution bar.

Synthetic bars, neutral textbook targets, hand-checked fills (commission 0.01 per share where it shows).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

NAN = float("nan")
CAPITAL = 100_000.0
OPTIONS = {"core": "rust_only", "fee_model": "commission", "liquidate_on_end": False}
HERE = "tests.test_rust_target_weight_books"


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, HERE)


@pt.column("w")
def tenth(bars):
    """A weight of 0.1 on every bar the symbol has (NaN elsewhere)."""
    return bars.C * 0.0 + 0.1


def _frame(symbols=("AAA",), bars=8, absent=(), **columns):
    """Rising synthetic bars; `absent` drops (symbol, row) pairs; each column is a list per symbol or one list."""
    dates = pd.bdate_range("2024-01-02", periods=bars)
    index = pd.MultiIndex.from_product([dates, list(symbols)], names=["date", "symbol"])
    rows = np.repeat(np.arange(bars), len(symbols))
    close = 100.0 + rows + np.tile(np.arange(len(symbols)) * 10.0, bars)
    frame = pd.DataFrame({"O": close - 0.5, "H": close + 1, "L": close - 1, "C": close, "V": 1e6}, index=index)
    for name, values in columns.items():
        frame[name] = np.asarray(values, dtype=float).T.ravel() if np.ndim(values) == 2 else np.asarray(values, float)
    keep = [(r, s) not in set(absent) for r, s in zip(rows, np.tile(list(symbols), bars))]
    return frame[keep]


def _owner(name, formula, timing="this_close", **fields):
    fields = {"qty_type": "shares", "commission": "0.01 * Shares", **fields}
    return pt.AdvancedStrategy(name=name, side="long", entry_setup="", exit_rule="", position_mode="target",
                               quantity_expr=formula, entry_time=timing, exit_time=timing, **fields)


def _run(strategies, frame, **options):
    result = run_backtest(strategies, frame, CAPITAL, {**OPTIONS, **options})
    rows = result if isinstance(result, list) else [result]
    assert all(row.get("core_path") == "rust" for row in rows)
    return rows


def _target(rows, name="PORTFOLIO"):
    """A row's target payload: the account's (PORTFOLIO, else the only row) or one owner's."""
    row = next((row for row in rows if row.get("strategy_name") == name), rows[0])
    return row["target"]


def _external(rows):
    """The account's external fills: (bar, boundary, symbol, signed shares, price, commission)."""
    return [(f["bar_index"], f["execution_boundary"], f["symbol"], f["signed_quantity"], f["execution_price"],
             f["commission"]) for f in _target(rows)["external_fills"]]


def _account_curve(rows):
    return list(rows[0]["portfolio_equity_curve"])


def _own_fills(rows, name="PORTFOLIO"):
    """An owner's fills (its own payload's), without the owner's position in the strategy list."""
    return [{k: v for k, v in f.items() if k != "strategy_index"} for f in _target(rows, name)["fills"]]


# 1. Column reads on partial history --------------------------------------------------------------------------------

def test_a_column_read_on_a_late_listing_and_a_dropout_decides_only_on_the_symbols_rows():
    """BBB lists on row 3, CCC drops out after row 4. A NextOpen weight of 0.1 read from a column decides on the
    previous row: BBB's first decision is its first row (filled at row 4's open), CCC's last its last row (nothing
    fills after it). Outside a symbol's rows the column is NaN: no decision, the position is held."""
    frame = _frame(("AAA", "BBB", "CCC"), absent=[(r, "BBB") for r in range(3)] + [(r, "CCC") for r in range(5, 8)])
    owner = _owner("w", "W", "next_open", qty_type="weight", commission="0")
    rows = _run([owner], frame, feature_providers=[Column(f"{HERE}:tenth", alias="W", causal_check="off")])
    adjustments = _target(rows)["adjustments"]
    first = {symbol: min(a["bar_index"] for a in adjustments if a["symbol"] == symbol) for symbol in ("AAA", "BBB", "CCC")}
    assert first == {"AAA": 1, "BBB": 4, "CCC": 1}
    assert max(a["bar_index"] for a in adjustments if a["symbol"] == "CCC") <= 5
    fills = _external(rows)
    assert [f[:3] for f in fills if f[2] == "BBB"][0] == (4, "next_open", "BBB")
    assert not [f for f in fills if f[2] == "CCC" and f[0] > 4]


def test_a_data_column_read_on_a_partial_range_agrees_with_the_python_engine():
    frame = _frame(("AAA", "BBB"), absent=[(r, "BBB") for r in range(3)] + [(7, "AAA")],
                   W=[[0.1, 0.1, 0.2, 0.2, 0.1, 0.3, 0.3, 0.1], [0.1] * 8])
    owner = _owner("w", "W", "next_open", qty_type="weight", commission="0")
    rust = _external(_run([owner], frame))
    python = run_backtest([owner], frame, CAPITAL, {**OPTIONS, "core": "python"})
    assert rust == [(f["bar_index"], f["execution_boundary"], f["symbol"], f["signed_quantity"], f["execution_price"],
                     f["commission"]) for f in python["target"]["external_fills"]]


# 2. Trackers in their own batches ----------------------------------------------------------------------------------

REAL = ("real", "Q", False)
Q = [2, 2, 0, 0, 3, 3, 1, 1]


def _book(order, frame=None, timing="next_open", **options):
    """Target owners (name, formula, tracker) on one symbol; the account's results and each owner's."""
    frame = _frame(Q=Q) if frame is None else frame
    strategies = [_owner(name, formula, timing, is_tracker=tracker) for name, formula, tracker in order]
    return _run(strategies, frame, **options)


def _account(rows, real=("real",)):
    """What the account sees: its equity curve, external fills (shares, prices, commissions) and each real owner's
    own fills and curve."""
    own = {name: ([(f["bar_index"], f["signed_quantity"], f["execution_price"], f["commission"])
                   for f in _target(rows, name)["fills"]], list(_row(rows, name)["equity_curve"])) for name in real}
    return _account_curve(rows), _external(rows), own


def _row(rows, name):
    return next(row for row in rows if row.get("strategy_name") == name)


def test_an_opposing_tracker_does_not_net_the_real_fill():
    baseline = _book([REAL, ("real2", "Q / 2", False)])
    combined = _book([REAL, ("tracker", "-Q", True), ("real2", "Q / 2", False)])
    assert _account(combined, ("real", "real2")) == _account(baseline, ("real", "real2"))
    tracker = _target(combined, "tracker")
    assert [f["signed_quantity"] for f in tracker["fills"]][:1] == [-2.0]
    adjustment = next(a for a in tracker["adjustments"] if a["bar_index"] == 1)
    assert adjustment["broker_net_quantity_before"] == adjustment["broker_net_quantity_after"] == 3.0  # the real 2 + 1


def test_a_tracker_only_book_moves_no_account_money():
    rows = _book([("tracker", "-Q", True)])
    assert _account_curve(rows) == [CAPITAL] * 8
    assert _external(rows) == []
    assert [f["signed_quantity"] for f in _target(rows, "tracker")["fills"]][:1] == [-2.0]


@pytest.mark.parametrize("order", [
    [("tracker_a", "-Q", True), REAL],
    [("tracker_b", "Q * 3", True), REAL, ("tracker_a", "-Q", True)],
])
@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_trackers_on_off_and_reordered_leave_the_account_unchanged(order, timing):
    """Cash (the account curve), fills, commissions and turnover (the external fills) are the same with trackers on,
    off and in any order."""
    baseline = _book([REAL], timing=timing)
    combined = _book(order, timing=timing)
    assert _account_curve(combined) == _account_curve(baseline)
    assert _external(combined) == _external(baseline)
    assert _own_fills(combined, "real") == _own_fills(baseline)


def test_a_tracker_does_not_take_the_real_volume_budget():
    frame = _frame(Q=Q, V=[1.0] * 8)
    options = {"max_volume_participation": 0.5}
    baseline = _book([REAL], frame, **options)
    combined = _book([REAL, ("tracker", "-Q", True)], frame, **options)
    assert _external(combined) == _external(baseline) and _external(baseline)
    assert _account_curve(combined) == _account_curve(baseline)
    # the tracker is not held to the budget either: its full target fills at once
    assert [f["signed_quantity"] for f in _target(combined, "tracker")["fills"]][:1] == [-2.0]


def test_a_tracker_does_not_offset_a_real_account_cap():
    frame = _frame(Q=[0.4] * 8)
    options = {"max_symbol_exposure": 0.2}
    baseline = _run([_owner("real", "Q", "next_open", qty_type="weight")], frame, **options)
    combined = _run([_owner("real", "Q", "next_open", qty_type="weight"),
                     _owner("tracker", "-Q", "next_open", qty_type="weight", is_tracker=True)], frame, **options)
    assert _external(combined) == _external(baseline)
    assert _account_curve(combined) == _account_curve(baseline)
    tracker = [f["signed_quantity"] for f in _target(combined, "tracker")["fills"]]
    real = [f[3] for f in _external(baseline)]
    assert abs(tracker[0]) > abs(real[0])  # the account's cap does not bind the tracker


def test_a_tracker_liquidation_at_the_end_moves_no_account_money():
    baseline = _book([REAL], liquidate_on_end=True)
    combined = _book([REAL, ("tracker", "-Q", True)], liquidate_on_end=True)
    assert _account_curve(combined) == _account_curve(baseline)
    assert _external(combined) == _external(baseline)


def test_a_tracker_keeps_its_commission_off_the_account():
    """Q = 2 shares at 0.01 per share: the tracker's own fill pays 0.02, the account none of it."""
    baseline = _book([REAL])
    combined = _book([REAL, ("tracker", "-Q", True)])
    assert _account_curve(combined) == _account_curve(baseline)
    fill = _target(combined, "tracker")["fills"][0]
    assert fill["commission"] == pytest.approx(0.02)
    assert list(_row(combined, "tracker")["equity_curve"])[1] < CAPITAL  # its own curve pays it


def test_a_tracker_sizes_a_weight_from_its_own_marked_equity():
    """Half its equity at each close: 500 shares at 100 from 100_000; at 200 its equity is 150_000, so 375 shares;
    the account stays at its capital."""
    frame = _frame(bars=2)
    frame[["O", "H", "L", "C"]] = [[100.0, 101.0, 99.0, 100.0], [200.0, 201.0, 199.0, 200.0]]
    rows = _run([_owner("tracker", "0.5", qty_type="weight", commission="0", is_tracker=True)], frame)
    assert [f["signed_quantity"] for f in _target(rows, "tracker")["fills"]] == [500.0, -125.0]
    assert _account_curve(rows) == [CAPITAL, CAPITAL]


def test_event_owner_trackers_leave_the_account_unchanged():
    frame = _frame(Qo=[NAN, 0, NAN, 4, NAN, 0, NAN, 2], Qc=[3, NAN, 5, NAN, 1, NAN, 2, NAN])

    def events(name, sign, tracker):
        return pt.AdvancedStrategy(name=name, side="long", entry_setup="", exit_rule="", position_mode="target",
                                   qty_type="shares", commission="0.01 * Shares", is_tracker=tracker,
                                   target_events={"next_open": f"{sign}Qo", "this_close": f"{sign}Qc"})

    baseline = _run([events("real", "", False)], frame)
    for order in ([events("t", "-", True), events("real", "", False)],
                  [events("real", "", False), events("t", "-", True), events("u", "2 * ", True)]):
        combined = _run(order, frame)
        assert _account_curve(combined) == _account_curve(baseline)
        assert _external(combined) == _external(baseline)
        assert [f["signed_quantity"] for f in _target(combined, "t")["fills"]][:2] == [-3.0, 3.0]


def test_a_group_cap_over_a_tracker_target_member_is_refused_by_name():
    from photontest.engine.rust.dispatch import RustFallbackRefused

    groups = [{"name": "book", "strategies": ["real", "tracker"], "max_positions": 1}]
    with pytest.raises(RustFallbackRefused, match="StatsGroup 'book' caps with a tracker target member"):
        _book([REAL, ("tracker", "-Q", True)], stats_groups=groups)


def test_a_tracker_target_formula_reading_the_book_is_refused_by_name():
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises(RustFallbackRefused, match="tracker's quantity_expr reading the book"):
        _book([REAL, ("tracker", "PositionShares + 1", True)])


# 3. Universe membership ---------------------------------------------------------------------------------------------

MEMBER = [True, True, True, False, False, False, True, True]

CORES = [("rust_only", None), ("python", "off"), ("python", "auto")]


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("timing, expected", [
    ("this_close", [(0, 10.0), (4, -5.0), (5, -5.0), (6, 10.0)]),
    ("next_open", [(1, 10.0), (5, -5.0), (6, -5.0), (7, 10.0)]),
])
def test_outside_the_universe_a_target_reduces_or_closes_but_never_opens_or_adds(core, timing, expected):
    """Member on rows 0-2 and 6-7. Targets 10, 10, 10, then 20 (not a member: the add is refused, 10 held), 5 (a
    reduction: allowed), -10 (a reversal through flat: only its closing leg), 10 (a member again: opens). Eligibility
    is read on the decision row (the previous row for next_open)."""
    frame = _frame(Q=[10, 10, 10, 20, 5, -10, 10, 10])
    frame["is_in_universe"] = MEMBER
    owner = _owner("u", "Q", timing, commission="0")
    core, bar_core = core
    result = run_backtest([owner], frame, CAPITAL, {**OPTIONS, "core": core, **({"bar_core": bar_core} if bar_core else {})})
    assert [(f["bar_index"], f["signed_quantity"]) for f in result["target"]["external_fills"]] == expected


def test_an_event_owner_reads_membership_on_each_events_decision_row():
    """The open event decides on the previous row, the close on its own: a close decision on row 3 (not a member)
    cannot open, the open of row 7 (decided on row 6, a member) can."""
    frame = _frame(Qo=[NAN] * 6 + [10, NAN], Qc=[NAN, NAN, NAN, 10, NAN, NAN, NAN, NAN])
    frame["is_in_universe"] = MEMBER
    owner = pt.AdvancedStrategy(name="ev", side="long", entry_setup="", exit_rule="", position_mode="target",
                                qty_type="shares", target_events={"next_open": "Qo", "this_close": "Qc"})
    assert [(f[0], f[1], f[3]) for f in _external(_run([owner], frame))] == [(7, "next_open", 10.0)]


def test_a_universe_column_beside_an_ordinary_strategy_holds_for_both():
    frame = _frame(Q=[10] * 8)
    frame["is_in_universe"] = MEMBER
    ordinary = pt.AdvancedStrategy(name="ord", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2",
                                   qty_type="shares", quantity=5, max_positions=1)
    rows = _run([_owner("u", "Q"), ordinary], frame)
    rules = next(row for row in rows if row.get("trades") and not row.get("target"))
    decided = {row for row, member in enumerate(MEMBER) if member}
    # the target trades at its decision row's close, the rule strategy at the next open
    assert {fill[0] for fill in _external(rows) if fill[3] > 0} <= decided
    assert {trade["entry_date"] - 1 for trade in rules["trades"]} <= decided


# 4. The open decision never reads its execution bar (DESIGN 1b section 5, test c) -----------------------------------

@pt.column("w", warmup=2)
def momentum_weight(bars):
    """Causal: a weight of 0.2 on a symbol whose close rose over two bars and whose volume rose too, else 0."""
    up = (bars.C > bars.C.shift(2)) & (bars.V > bars.V.shift(1))
    return up.astype(float).where(bars.C.notna()) * 0.2


@pytest.mark.parametrize("t", [3, 5])
def test_changing_every_input_of_the_execution_bar_leaves_the_open_decision_unchanged(t):
    """An event owner reads a column at both events. Changing every input of row t+1 and later (O, H, L, C, V, the data
    column) changes the column there, but the open decision made on row t (traded at row t+1's open) and every
    decision before it stay the same in the target payload."""
    symbols = ("AAA", "BBB", "CCC")
    bars = 10
    rng = np.random.default_rng(3)
    frame = _frame(symbols, bars=bars, X=rng.normal(size=(3, bars)))
    frame["C"] = frame["C"] * (1 + 0.03 * rng.normal(size=len(frame)))
    frame["H"] = frame[["O", "C"]].max(axis=1) + 1
    frame["L"] = frame[["O", "C"]].min(axis=1) - 1
    frame["V"] = 1e6 * (1 + rng.random(len(frame)))
    changed = frame.copy()
    later = changed.index.get_level_values(0) >= changed.index.get_level_values(0).unique()[t + 1]
    for column in ("O", "H", "L", "C"):
        changed.loc[later, column] *= np.linspace(0.7, 1.4, int(later.sum()))
    changed.loc[later, "V"] *= 3.0
    changed.loc[later, "X"] = -changed.loc[later, "X"]
    owner = pt.AdvancedStrategy(name="ev", side="long", entry_setup="", exit_rule="", position_mode="target",
                                qty_type="weight", target_events={"next_open": "W + 0 * X", "this_close": "W"})
    providers = [Column(f"{HERE}:momentum_weight", alias="W", causal_check="off")]

    def decided(rows, through_open=True):
        """The decisions (capital, target set), their adjustments and their planned orders, up to the open of t+1."""
        payload = _target(rows)
        keep = {d["decision_id"] for d in payload["decisions"]
                if d["bar_index"] <= t or (through_open and d["bar_index"] == t + 1 and d["event"] == "open")}
        decisions = sorted((d["decision_id"], d["capital"], d["target_set_hash"], d["order_count"])
                           for d in payload["decisions"] if (d["decision_id"] in keep) == through_open)
        adjustments = sorted((a["bar_index"], a["execution_boundary"], a["symbol"], a["raw_target"], a["target_quantity"],
                              a["reference_price"], a["requested_delta"], a["approved_delta"])
                             for a in payload["adjustments"] if (a["decision_id"] in keep) == through_open)
        orders = sorted(repr(sorted(o.items())) for o in payload["orders"] if (o["decision_id"] in keep) == through_open)
        return decisions, adjustments, orders

    before = _run([owner], frame, feature_providers=providers)
    after = _run([owner], changed, feature_providers=providers)
    assert any(bar == t + 1 and boundary == "next_open" for bar, boundary, *_ in decided(before)[1])
    assert decided(before)[2]  # planned orders are compared too
    assert decided(before) == decided(after)
    # the change is real: the later decisions move
    assert decided(before, through_open=False) != decided(after, through_open=False)



# 5. Review round (1b-B) -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("core", CORES)
def test_a_partly_filled_reversal_never_opens_outside_the_universe(core):
    """Hold 10; a member decision for -10 sells only 5 (the volume budget, half of the previous bar's 10), leaving a
    working -15. AAA then leaves the universe and the new target is -5: the remainder keeps only its closing part
    (-5, to flat, from the actual holding), so nothing ends short outside the universe."""
    frame = _frame(Q=[10, 10, -10, -5, -5, -5, -5, -5], V=[1e6] + [10] * 7)
    frame["is_in_universe"] = [True, True, True, False, False, False, False, False]
    core, bar_core = core
    result = run_backtest([_owner("u", "Q", commission="0")], frame, CAPITAL,
                          {**OPTIONS, "core": core, "max_volume_participation": 0.5,
                           **({"bar_core": bar_core} if bar_core else {})})
    assert [(f["bar_index"], f["signed_quantity"]) for f in result["target"]["external_fills"]] == [
        (1, 10.0), (2, -5.0), (3, -5.0)]


@pytest.mark.parametrize("core", CORES)
def test_a_formula_reads_the_supplied_membership_column(core):
    """If(is_in_universe, 10, 0) with valid prices on every row: out of the universe on rows 3-4, so it closes there
    and opens again on row 5."""
    frame = _frame()
    frame["is_in_universe"] = [True, True, True, False, False, True, True, True]
    core, bar_core = core
    result = run_backtest([_owner("u", "If(is_in_universe, 10, 0)", commission="0")], frame, CAPITAL,
                          {**OPTIONS, "core": core, **({"bar_core": bar_core} if bar_core else {})})
    assert [(f["bar_index"], f["signed_quantity"]) for f in result["target"]["external_fills"]] == [
        (0, 10.0), (3, -10.0), (5, 10.0)]


@pytest.mark.parametrize("tracker, membership", [(True, False), (False, True)])
def test_an_older_core_refuses_trackers_and_membership_by_name(monkeypatch, tracker, membership):
    import photon_rust_core

    from photontest.engine.rust.dispatch import RustFallbackRefused

    monkeypatch.setattr(photon_rust_core, "supports_target_trackers_and_membership", False)
    frame = _frame(Q=Q)
    if membership:
        frame["is_in_universe"] = [True] * 7 + [False]
    with pytest.raises(RustFallbackRefused, match="target trackers and a universe membership column need a newer"):
        _run([_owner("u", "Q", is_tracker=tracker)], frame)


def test_a_tracker_next_open_decision_ignores_the_opens_dividend():
    """Half its equity at 100: 500 shares from 100_000. A 2.00 dividend credits 1_000 at the open of row 2; the
    decision for that open was made at row 1's close, so it holds 500 (the credit is not known yet). Row 2's close
    knows it: 505 shares at row 3's open."""
    frame = _frame(dividend=[0, 0, 2, 0, 0, 0, 0, 0])
    frame[["O", "H", "L", "C"]] = [100.0, 101.0, 99.0, 100.0]
    rows = _run([_owner("tr", "0.5", "next_open", qty_type="weight", commission="0", is_tracker=True)], frame,
                corporate_action_policy="separate_actions")
    assert [(f["bar_index"], f["signed_quantity"]) for f in _target(rows, "tr")["fills"]] == [(1, 500.0), (3, 5.0)]


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
def test_two_trackers_in_either_order_give_the_same_results(timing):
    """With a fixed sizing capital each tracker's share comes from the equities fixed before any tracker trades, so
    no tracker reads another's fills (commissions included)."""
    frame = _frame(Q=[0.4, 0.2, 0.5, 0.1, 0.3, 0.6, 0.2, 0.4])
    a = _owner("a", "Q", timing, qty_type="weight", is_tracker=True)
    b = _owner("b", "-Q / 2", timing, qty_type="weight", is_tracker=True)
    options = {"fixed_sizing_capital": 50_000.0, "qty_lot_size": 0.0001}
    first, second = _run([a, b], frame, **options), _run([b, a], frame, **options)
    for name in ("a", "b"):
        assert _own_fills(first, name) == _own_fills(second, name) and _own_fills(first, name)
        assert list(_row(first, name)["equity_curve"]) == list(_row(second, name)["equity_curve"])


def test_a_tracker_only_run_reports_no_account_exposure():
    rows = _book([("tracker", "-Q", True)])
    assert all(v == 0.0 for v in rows[0]["portfolio_gross_exposure_frac"])
    assert any(v != 0.0 for v in rows[0]["gross_exposure_frac"])  # its own exposure stays


@pytest.mark.parametrize("core", CORES)
def test_a_zero_decision_without_an_execution_quote_settles_the_prior_target(core):
    """A next-open one-share buy of AAA is below the 500 minimum trade (suppressed, its target kept); the next decision
    (row 1) is zero, made at a close, while AAA has no bar to trade at (row 2): it settles the prior target anyway."""
    frame = _frame(("AAA", "BBB"), absent=[(2, "AAA")], Q=[[1, 0] + [NAN] * 6, [NAN] * 8])
    core, bar_core = core
    result = run_backtest([_owner("t", "Q", "next_open")], frame, CAPITAL,
                          {**OPTIONS, "core": core, "target_policy": {"min_trade_value": 500.0},
                           **({"bar_core": bar_core} if bar_core else {})})
    assert result["target"]["external_fills"] == []
    assert result["target"]["metrics"]["tracking_error_notional"] == 0.0
