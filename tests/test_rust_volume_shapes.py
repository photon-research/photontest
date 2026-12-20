"""Row 49: volume participation and spill shapes on the Rust core, against the Python loop.

[PY] driver.py: an entry fills at most max_volume_participation x the symbol's previous completed bar's volume (D8,
none on a fill bar that did not trade); an exit at most exit_volume_participation x that volume, less this bar's
earlier exits; volume_overflow="spill" carries an entry's cut remainder as a working order that shares the symbol's
per-bar budget. A Daily-only (coarse) symbol's previous completed bar is its last complete Daily session (the
coarse bindings' period_complete rows), its volume the Daily bar's.
"""
from __future__ import annotations

import pytest

from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.core_corpus_inputs import corporate_action_inputs
from tests.rust_core_reference import daily_last_row_bars_held, python_close_rule_plus_one

pytest.importorskip("photon_rust_core")


def _items(result):
    return result if isinstance(result, list) else [result]


def _trades(result):
    return [trade for row in _items(result) if row.get("strategy_name") != "PORTFOLIO"
            for trade in row.get("trades") or ()]


def _clocked(builder, seed, family, extra, case3):
    """A managed-clock or coarse corpus case with the volume options, strict on Rust (no fallback) and equal to Python
    (Daily-Intraday-1 cases 1 and 3 as the corpus tests take them)."""
    fn = getattr(corpus, builder)
    strategies, frame, options, capital = fn(seed) if family is None else fn(seed, family)
    options = {**options, **extra}
    with corporate_action_inputs():
        candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})
        python = python_close_rule_plus_one(strategies) if case3 else strategies
        reference = run_backtest(python, frame, capital, {**options, "core": "python"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _items(candidate))
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    return reference, candidate, (strategies, frame, options, capital)


# --- (a) managed clocks and Daily-only (coarse) symbols --------------------------------------------------------------

CLOCKED = [("hetero_session_case", 0, None, True), ("coarse_case", 0, "windows", False),
           ("coarse_case", 2, "close", False), ("coarse_case", 6, "mixed", True)]
VOLUME = [{"max_volume_participation": 0.002}, {"exit_volume_participation": 0.0005},
          {"max_volume_participation": 0.002, "exit_volume_participation": 0.0005},
          {"slippage_model": "sqrt_impact", "slippage_model_coef": 0.05},
          {"max_volume_participation": 0.002, "volume_overflow": "spill"}]


@pytest.mark.parametrize("extra", VOLUME, ids=["entry", "exit", "both", "sqrt_impact", "spill"])
@pytest.mark.parametrize("builder,seed,family,case3", CLOCKED)
def test_participation_on_managed_clocks_and_coarse_symbols(builder, seed, family, case3, extra):
    reference, _, (strategies, frame, options, capital) = _clocked(builder, seed, family, extra, case3)
    # the cap (the impact) binds: the run differs from the same run without it
    plain = {key: value for key, value in options.items() if key not in extra}
    with corporate_action_inputs():
        uncapped = run_backtest(strategies, frame, capital, {**plain, "core": "python"})
    key = lambda t: (t["symbol"], t["entry_date"], t["shares"], t.get("exit_date"),  # noqa: E731
                     t["entry_price"], t["exit_price"])
    assert sorted(map(key, _trades(reference))) != sorted(map(key, _trades(uncapped)))


def _binds(strategies, frame, options, reference, keys, capital=100_000.):
    """The volume option binds: the Python run differs from the same run without it."""
    plain = run_backtest(strategies, frame, capital, {key: value for key, value in options.items() if key not in keys}
                         | {"core": "python"})
    key = lambda t: (t["symbol"], t["entry_date"], t["shares"], t.get("exit_date"), t["entry_price"])  # noqa: E731
    assert sorted(map(key, _trades(reference))) != sorted(map(key, _trades(plain)))


# --- (b) the entry cap beside the account, exposure and StatsGroup money caps ------------------------------------------

CAPS = {
    "symbol_exposure": {"max_symbol_exposure": .2},
    "net_exposure": {"exposure_mode": "weight", "max_net_exposure": .4},
    "gross_long_short": {"exposure_mode": "weight", "max_gross_exposure": .5, "max_long_net_exposure": .4},
    "invested": {"max_invested": 30_000.},
    "group_values": {"stats_groups": [{"name": "g", "strategies": ["S", "T"], "max_gross_exposure": .4,
                                       "max_symbol_exposure": .2}], "rt_group_caps": True},
    "group_cash_floor": {"stats_groups": [{"name": "g", "strategies": ["S", "T"], "min_free_cash": 60_000.}],
                         "rt_group_caps": True},
}


@pytest.mark.parametrize("timing", ["next_open", "this_close"])
@pytest.mark.parametrize("caps", sorted(CAPS))
def test_entry_cap_beside_money_caps(caps, timing):
    """[PY] the allocator reserves each order's whole size in the money caps; the fill is then cut to the volume
    cap (the uncut size stays reserved until the fill, the cut fill books its own value)."""
    from photontest import AdvancedStrategy

    base = dict(side="long", entry_setup="BarNum % 4 == 1", entry_time=timing, exit_rule="BarsHeld >= 3",
                qty_type="percent", quantity=.15, max_positions=3, setup_score="C / C[1]")
    strategies = [AdvancedStrategy(**(base | {"name": "S"})),
                  AdvancedStrategy(**(base | {"name": "T", "side": "short", "entry_setup": "BarNum % 3 == 0"}))]
    frame = _panel(symbols=("A", "B", "C"))
    options = {**DAILY, "max_volume_participation": .05, **CAPS[caps]}
    reference, _ = _strict(strategies, frame, options)
    _binds(strategies, frame, options, reference, ("max_volume_participation",))


@pytest.mark.parametrize("family,seed", [(f, s) for f in ("group_caps_case", "capital_case") for s in (1, 2)])
def test_entry_cap_beside_money_caps_corpus(family, seed):
    strategies, frame, options, capital = getattr(corpus, family)(seed)[:4]
    _strict(strategies, frame, {**options, "max_volume_participation": .001}, capital)


# --- (c) the exit cap with rebalance trims and margin liquidations ---------------------------------------------------

def _strict(strategies, frame, options, capital=100_000.):
    """Rust (rust_only, no fallback) equals the Python loop exactly, warnings and maintenance records included."""
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _items(candidate))
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    for expected, actual in zip(_items(reference), _items(candidate)):
        for key in ("warning_events", "maintenance_decisions", "maintenance_terminal_status"):
            assert actual.get(key) == expected.get(key), key
    return reference, candidate


def _prices(closes, volume=1_000.):
    import numpy as np
    import pandas as pd

    closes = np.asarray(closes, dtype=float)
    dates = pd.date_range("2025-01-01", periods=len(closes))
    return pd.DataFrame({**{k: closes for k in "OHLC"}, "V": volume},
                        index=pd.MultiIndex.from_product([dates, ["ES"]], names=["date", "symbol"]))


RT = {"selector_mode": "realtest", "allocator_mode": "realtest", "rt_selection_mode": "turns",
      "use_prev_bar_for_entries": False, "liquidate_on_end": True, "bar_core": "off"}


@pytest.mark.parametrize("mode", ["propose_conservative", "schedule_conservative"])
def test_exit_cap_with_margin_liquidation(mode):
    """The breach's next-open liquidation closes at most the exit cap's share a bar and drains the rest."""
    from photontest import AdvancedStrategy

    frame = _prices([100, 100, 5, 5, 5, 5, 5, 5.], volume=1_000.)
    strategy = AdvancedStrategy(name="margin", side="long", entry_setup="BarNum == 1", entry_time="this_close",
                                exit_rule="0", qty_type="shares", quantity=10)
    reference, _ = _strict([strategy], frame, {**RT, "futures_margin": 50, "maintenance_margin_frac": .5,
                                               "maintenance_action_mode": mode, "liquidate_on_end": False,
                                               "exit_volume_participation": .004}, capital=1000.)
    if mode == "schedule_conservative":
        pieces = [t for t in reference["trades"] if t["exit_kind"] == "maintenance_liquidation"]
        assert pieces and all(t["shares"] <= 4. for t in pieces)


@pytest.mark.parametrize("mode", ["threshold", "calendar"])
def test_exit_cap_with_rebalance_trims(mode):
    """A trim is an exit: it fills at most the exit cap's share of the bar and the rest drains on later bars."""
    import numpy as np
    from photontest import AdvancedStrategy

    closes = np.tile([50., 150.], (12, 1)) * np.linspace(1., 1.4, 12)[:, None] ** np.array([0., 1.])
    import pandas as pd
    dates = pd.bdate_range("2024-01-02", periods=12)
    frame = pd.DataFrame({"O": closes.ravel(), "H": closes.ravel() + .01, "L": closes.ravel() - .01,
                          "C": closes.ravel(), "V": 2_000.},
                         index=pd.MultiIndex.from_product([dates, ["S0", "S1"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="p", side="long", entry_setup="BarNum == 1", setup_score="1",
                                entry_time="next_open", exit_rule="False", max_positions=4, qty_type="shares",
                                quantity=100.)
    options = {**RT, "timeframe": "1d", "qty_round_step": 0, "fee_model": "commission",
               "rebalance_mode": mode, "rebalance_threshold_pct": 2., "rebalance_frequency": "weekly",
               "rebalance_target_weights": {"p": .2}, "exit_volume_participation": .005}
    reference, _ = _strict([strategy], frame, options)
    trims = [t for t in reference["trades"] if t["exit_kind"] == "rebalance_trim"]
    assert trims and all(t["shares"] <= 10. + 1e-9 for t in trims)


# --- (f) the exit cap with the same-close slot release ----------------------------------------------------------------

@pytest.mark.parametrize("cap", [.05, .2])
def test_exit_cap_with_same_close_release(cap):
    """[PY] _rt_next_open_exit_release_mask releases the slot of a static ThisClose exit before the close entries,
    whether or not the exit cap then closes it in full; a capped exit drains on later bars."""
    import numpy as np
    import pandas as pd
    from photontest import AdvancedStrategy

    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2024-01-02", periods=30)
    parts = []
    for symbol in ("A", "B", "C"):
        close = 100. * np.exp(np.cumsum(rng.normal(0, .02, 30)))
        parts.append(pd.DataFrame({"O": close, "H": close * 1.01, "L": close * .99, "C": close,
                                   "V": rng.uniform(800., 1200., 30).round()},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    frame = pd.concat(parts).sort_index()
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="C > C[1]", setup_score="C / C[1]",
                                entry_time="this_close", exit_rule="BarsHeld >= 2", exit_time="this_close",
                                qty_type="shares", quantity=100., max_positions=1)
    reference, _ = _strict([strategy], frame, {**RT, "timeframe": "1d", "exit_volume_participation": cap})
    assert reference["trades"]


# --- (g) participation with a route slippage formula ------------------------------------------------------------------

def _panel(n=40, symbols=("A", "B"), seed=3):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    parts = []
    for symbol in symbols:
        close = 100. * np.exp(np.cumsum(rng.normal(0, .02, n)))
        open_ = close * np.exp(rng.normal(0, .01, n))
        high = np.maximum(open_, close) * (1. + rng.uniform(0, .02, n))
        low = np.minimum(open_, close) * (1. - rng.uniform(0, .02, n))
        parts.append(pd.DataFrame({"O": open_, "H": high, "L": low, "C": close,
                                   "V": rng.uniform(300., 3000., n).round()},
                                  index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


DAILY = {"timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
         "fee_model": "commission", "bar_core": "off"}


@pytest.mark.parametrize("extra", [
    {"max_volume_participation": .02},
    {"max_volume_participation": .02, "volume_overflow": "spill"},
    {"exit_volume_participation": .02},
], ids=["entry", "spill", "exit"])
@pytest.mark.parametrize("route", [
    {"open_slip": "FillPrice * .002"},
    {"close_slip": "0.05", "entry_time": "this_close", "exit_time": "this_close"},
    {"limit_slip": "FillPrice * .001", "entry_limit": "C * .99", "entry_time": "intraday"},
    {"stop_slip": "0.03", "exit_stop": "FillPrice * .97", "exit_limit": "FillPrice * 1.03"},
], ids=["open", "close", "limit", "stop"])
def test_participation_with_a_route_slippage_formula(route, extra):
    from photontest import AdvancedStrategy

    fields = dict(name="S", side="long", entry_setup="BarNum % 4 == 1", entry_time="next_open",
                  exit_rule="BarsHeld >= 3", qty_type="shares", quantity=60., max_positions=2)
    _strict([AdvancedStrategy(**(fields | route))], _panel(), {**DAILY, **extra})


# --- (e) volume spill beside the other order paths and reservations ---------------------------------------------------

SPILL = {**DAILY, "max_volume_participation": .02, "volume_overflow": "spill"}
SPILL_SHAPES = {
    "sequential": ({}, {"selector_mode": "sequential", "allocator_mode": "sequential"}),
    "separate_cash": ({}, {"shared_cash": False}),
    "stats_group": ({}, {"stats_groups": [{"name": "g", "strategies": ["S", "T"], "max_positions": 3}],
                         "rt_group_caps": True}),
    "pyramid": ({"allow_pyramid": True, "max_pyramid": 3, "entry_setup": "BarNum % 4 >= 1"}, {}),
    "next_open_limit": ({"entry_limit": "C * 1.01"}, {}),
    "day_order": ({"entry_limit": "C * 1.01", "entry_time": "intraday", "entry_order_tif": "day"}, {}),
    "next_close": ({"entry_time": "next_close"}, {}),
    "qty_price_fill": ({"qty_type": "money", "quantity": 6_000., "qty_price": "fill_price"}, {}),
    "entry_skip_each_bar": ({"entry_skip": "C > C[1] * 1.03", "entry_skip_each_bar": True}, {}),
    "allow_missing_bar": ({"allow_missing_bar": True}, {}),
    "qty_final": ({"qty_final": "Shares - 5"}, {}),
    "futures_margin": ({}, {"futures_margin": 2_000.}),
    "rebalance": ({"exit_rule": "BarsHeld >= 9"}, {"rebalance_mode": "threshold", "rebalance_threshold_pct": 1.,
                                                   "rebalance_target_weights": {"S": .05, "T": .05}}),
    "tracker": ({"is_tracker": True}, {}),
}


def test_spill_beside_a_stop_limit_entry_stays_refused():
    """[PY] a stop-limit remainder's resting legs after a partial fill are not copied: a named refusal."""
    from photontest import AdvancedStrategy

    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum % 4 == 1", entry_time="intraday",
                                entry_stop="C * 1.002", entry_limit="C * 1.02", exit_rule="BarsHeld >= 3",
                                qty_type="shares", quantity=60., max_positions=2)
    reference = run_backtest([strategy], _panel(), 100_000., {**SPILL, "core": "python"})
    candidate = run_backtest([strategy], _panel(), 100_000., {**SPILL, "core": "rust"})
    assert "volume spill remainder of a stop-limit entry" in candidate["core_fallback"]["reason"]
    assert compare_results(reference, candidate, kind="case", exact=True).passed


# [PY] _reserved_order_values: a spilled market remainder reserves money-cap room at its position's fill price; the
# core reserves it at the order's anchor, so these stay refused by name (the fallback is Python's result)
SPILL_RESERVING = {
    "leverage": ({"qty_type": "percent", "quantity": .6}, {"enable_leverage": True, "max_leverage": 2.}),
    "exposure_caps": ({}, {"exposure_mode": "weight", "max_symbol_exposure": .08, "max_net_exposure": .15}),
    "invested": ({}, {"max_invested": 8_000.}),
    "group_values": ({}, {"stats_groups": [{"name": "g", "strategies": ["S", "T"], "max_gross_exposure": .1}],
                          "rt_group_caps": True}),
}


@pytest.mark.parametrize("shape", sorted(SPILL_RESERVING))
def test_spill_market_remainder_beside_money_caps_stays_refused(shape):
    from photontest import AdvancedStrategy

    fields, options = SPILL_RESERVING[shape]
    base = dict(side="long", entry_setup="BarNum % 4 == 1", entry_time="next_open", exit_rule="BarsHeld >= 3",
                qty_type="shares", quantity=60., max_positions=2)
    strategies = [AdvancedStrategy(**(base | {"name": "S"} | fields)),
                  AdvancedStrategy(**(base | {"name": "T", "entry_setup": "BarNum % 3 == 0"}))]
    reference = run_backtest(strategies, _panel(), 100_000., {**SPILL, **options, "core": "python"})
    candidate = run_backtest(strategies, _panel(), 100_000., {**SPILL, **options, "core": "rust"})
    assert all(row["core_path"] == "python" for row in _items(candidate))
    assert "capped-size reservations" in _items(candidate)[-1]["core_fallback"]["reason"]
    assert compare_results(reference, candidate, kind="case", exact=True).passed


@pytest.mark.parametrize("shape", sorted(SPILL_SHAPES))
def test_spill_beside_another_order_path(shape):
    from photontest import AdvancedStrategy

    fields, options = SPILL_SHAPES[shape]
    base = dict(side="long", entry_setup="BarNum % 4 == 1", entry_time="next_open", exit_rule="BarsHeld >= 3",
                qty_type="shares", quantity=60., max_positions=2)
    strategies = [AdvancedStrategy(**(base | {"name": "S"} | fields)),
                  AdvancedStrategy(**(base | {"name": "T", "entry_setup": "BarNum % 3 == 0"}))]
    reference, _ = _strict(strategies, _panel(), {**SPILL, **options})
    _binds(strategies, _panel(), {**SPILL, **options}, reference, ("max_volume_participation", "volume_overflow"))


def test_pyramid_add_takes_the_remaining_spill_budget():
    """R4.2: under spill a pyramid add fills at most what the symbol's earlier fills of the bar left of its
    participation budget, and debits what it takes ([PY] SPILL-11)."""
    from photontest import AdvancedStrategy

    frame = _panel(n=30, symbols=("A",))
    frame["V"] = 2_000.
    opener = AdvancedStrategy(name="T", side="long", entry_setup="BarNum % 2 == 0", entry_time="next_open",
                              exit_rule="BarsHeld >= 1", qty_type="shares", quantity=30., max_positions=1)
    adder = AdvancedStrategy(name="S", side="long", entry_setup="BarNum >= 1", entry_time="next_open",
                             exit_rule="BarsHeld >= 8", qty_type="shares", quantity=30., max_positions=1,
                             allow_pyramid=True, max_pyramid=6)
    options = {**SPILL, "allow_multi_strategy_same_symbol": True}
    reference, _ = _strict([opener, adder], frame, options)
    _binds([opener, adder], frame, options, reference, ("max_volume_participation", "volume_overflow"))
