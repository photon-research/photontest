"""Review batch P1-6 (2026-11-03): size-based costs charge entries, calendar-day order expiry
uses the run's session length, money and enum options fail closed, order priorities decode
their creation bar, and global futures margin counts futures only."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


class _S:
    name = "s"
    max_positions = 1
    side = "long"
    qty_type = "shares"
    quantity = 100.0
    entry_setup = "entry"
    setup_score = "1"
    entry_limit = None
    entry_stop = None
    exit_rule = "0"


def _flat(d=4, n=1, vol=10_000.0, low=None, entry_bar=0):
    px = np.full((d, n), 100.0)
    L = px.copy() if low is None else np.asarray(low, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool)
    entry[entry_bar, :] = True
    return {"O": px.copy(), "H": px.copy(), "L": L, "C": px.copy(), "V": np.full((d, n), vol),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}


def _run(options, *, mats=None, strat=None):
    p = compile_portfolio([strat or _S()], mats or _flat(), options={"use_prev_bar_for_entries": False},
                          initial_capital=1e7)
    return run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True, **options})


# DRV1-00 / DRV1-10 -------------------------------------------------------------------------

@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_sqrt_impact_charges_entry(bar_core) -> None:
    # 100 shares of 10,000: 0.1 * sqrt(0.01) * 1e4 = 100 bps on each side (D8: the previous bar's
    # volume, so the entry is on bar 1)
    st = _run({"slippage_model": "sqrt_impact", "slippage_model_coef": 0.1, "bar_core": bar_core},
              mats=_flat(entry_bar=1))
    assert st.core_path == ("core" if bar_core == "auto" else None)
    (trade,) = st.trades[0]
    assert trade["entry_price"] == pytest.approx(101.0, rel=1e-12)
    assert trade["exit_price"] == pytest.approx(99.0, rel=1e-12)


def test_linear_impact_charges_entry() -> None:
    # linear: 0.5 * 0.01 * 1e4 = 50 bps on each side
    (trade,) = _run({"impact_model": "linear", "impact_model_coef": 0.5}, mats=_flat(entry_bar=1)).trades[0]
    assert trade["entry_price"] == pytest.approx(100.5, rel=1e-12)
    assert trade["exit_price"] == pytest.approx(99.5, rel=1e-12)


# DRV1-02 ------------------------------------------------------------------------------------

def _resting_limit(d, touch_bar, options):
    low = np.full(d, 100.0)
    low[touch_bar] = 89.0
    strat = _S()
    strat.entry_limit = "90"
    st = _run({"entry_order_days": 0, **options}, mats=_flat(d=d, low=low), strat=strat)
    return list(st.trades[0])


def test_crypto_1h_two_calendar_days_is_48_bars() -> None:
    # 2 calendar days of 24-hour crypto bars rest 48 bars, not the equity session's 14
    trades = _resting_limit(60, 30, {"timeframe": "1h", "market": "crypto", "entry_order_calendar_days": 2})
    assert [t["entry_date"] for t in trades] == [30]


def test_bars_per_session_override_used() -> None:
    # equity 1h with 4 bars a session: 2 days rest 8 bars, so a touch on bar 10 is too late
    opts = {"timeframe": "1h", "market": "equity", "bars_per_session": 4, "entry_order_calendar_days": 2}
    assert _resting_limit(20, 10, opts) == []
    assert [t["entry_date"] for t in _resting_limit(20, 6, opts)] == [6]


# DRV1-03 / RUN-02 / RUN-03 / RUN-04 / RUN-07 ------------------------------------------------

def test_misspelled_slippage_model_rejected() -> None:
    with pytest.raises(ValueError, match="slippage_model"):
        validate_photon_options({"slippage_model": "sqrt", "slippage_model_coef": 0.1})
    with pytest.raises(ValueError, match="slippage_model"):
        _run({"slippage_model": "sqrt"})


def test_misspelled_impact_model_rejected() -> None:
    with pytest.raises(ValueError, match="impact_model"):
        validate_photon_options({"impact_model": "square_root", "impact_model_coef": 1.0})
    with pytest.raises(ValueError, match="impact_model"):
        _run({"impact_model": "square_root"})


@pytest.mark.parametrize("key,value", [
    ("rt_rank_mode", "real_test"), ("rt_selection_mode", "turn"), ("ambiguity_mode", "stops"),
    ("price_on_market", "opn"), ("volume_overflow_remainder_policy", "cancelled"),
    ("event_realism_ambiguity_mode", "x"), ("entry_quantity_expr_timing", "fill"),
    ("exit_order_expr_timing", "prior")])
def test_unknown_enum_rejected_under_strict(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        validate_photon_options({key: value, "strict_exceptions": True})
    if key == "rt_selection_mode":  # L2: an error without strict_exceptions too (it was a warning and 'default')
        with pytest.raises(ValueError, match=key):
            validate_photon_options({key: value})
        return
    with pytest.warns(UserWarning, match=key):
        validate_photon_options({key: value})


@pytest.mark.parametrize("value", [0.0, -50.0, float("nan")])
def test_nonpositive_point_value_rejected(value) -> None:
    with pytest.raises(ValueError, match="point_value"):
        validate_photon_options({"point_value": value})


def test_max_new_entries_zero_means_zero() -> None:
    out = validate_photon_options({"max_new_entries": 0, "max_new_entries_per_strategy": 0})
    assert out["max_new_entries"] == 0 and out["max_new_entries_per_strategy"] == 0
    assert validate_photon_options({})["max_new_entries"] == 1_000_000


def test_string_false_is_false() -> None:
    out = validate_photon_options({"liquidate_on_end": "false", "shared_cash": "False",
                                   "allow_negative_free_cash": "0", "event_realism": np.bool_(False)})
    assert out["liquidate_on_end"] is False and out["shared_cash"] is False
    assert out["allow_negative_free_cash"] is False
    with pytest.raises(TypeError, match="liquidate_on_end"):
        validate_photon_options({"liquidate_on_end": "maybe", "strict_exceptions": True})


# DRV1-05 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_priority_decode_after_many_orders(bar_core) -> None:
    # Spill remainders take a priority t * 1_000_000 + counter. Three on bar 0 used to leave
    # the counter at 3 for bar 5's remainder; restarting each bar keeps the counter below
    # 1_000_000 however many orders the run made, so priority // 1_000_000 is the bar.
    # The bar's counter also numbers its allocation passes (one creation counter): bar 0's three
    # orders take 0-2 and their remainders, created at the fill, 3-5; bar 5's order 5_000_000 and
    # its remainder 5_000_001.
    d, n = 12, 4
    strat = _S()
    strat.max_positions = n
    mats = _flat(d=d, n=n, vol=10.0)  # 100 shares at 1 a bar: the remainders keep working
    mats["entry"][:, 3] = False
    mats["entry"][5, 3] = True
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    snaps = []
    st = run_simulation(p, selector_mode="realtest",
                        options={"bar_core": bar_core, "max_volume_participation": 0.1, "volume_overflow": "spill"},
                        snapshot_row=8, snapshot_sink=snaps.append)
    assert st.core_path == ("core" if bar_core == "auto" else None)
    prio = np.asarray(snaps[0].materialize()["carry"]["pend_entry_priority"])[0]
    assert prio.tolist() == [3, 4, 5, 5_000_001]
    assert (prio // 1_000_000).tolist() == [0, 0, 0, 5]


# DRV2-05 ------------------------------------------------------------------------------------

@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_stock_shares_not_futures_margin(bar_core, monkeypatch) -> None:
    # 300 SPY shares (point value 1) and 2 ES contracts (50) with futures_margin 5000 and
    # the 0.5 maintenance fraction: the requirement is 2 x 5000 x 0.5, not 302 x 5000 x 0.5.
    dates = pd.bdate_range("2025-01-06", periods=6)
    frame = pd.DataFrame([(day, sym, 100.0, 101.0, 99.0, 100.0, 1e9) for day in dates for sym in ("ES", "SPY")],
                         columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    real = run_module.run_simulation
    states = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        states.append(real(portfolio, **kwargs))
        return states[-1]

    monkeypatch.setattr(run_module, "run_simulation", forced)
    strategies = [AdvancedStrategy(name=f"{sym}_buy", symbols=[sym], side="long", entry_setup="True",
                                   exit_rule="False", max_positions=1, qty_type="shares", quantity=qty)
                  for sym, qty in (("ES", 2), ("SPY", 300))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_module.run_backtest(strategies, frame, 1_000_000.0, {
            "realtest_data_bindings": {"economics": True},
            "instrument_metadata_by_symbol": {"ES": {"point_value": 50, "price_currency": "USD"},
                                              "SPY": {"point_value": 1, "price_currency": "USD"}},
            "selector_mode": "realtest", "use_prev_bar_for_entries": False, "futures_margin": 5000.0})
    (st,) = states
    assert st.core_path == ("core" if bar_core == "auto" else None)
    held = st.maintenance_decisions[-1]
    assert float(st.shares[:, :].sum()) == 302.0
    assert held.requirement == pytest.approx(5000.0)


# DRV1-08 ------------------------------------------------------------------------------------

def test_bad_qty_min_warns_not_crashes() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = _run({"qty_min": "abc"})
    assert len(st.trades[0]) == 1
    assert any("qty_min" in str(w.message) for w in caught)
