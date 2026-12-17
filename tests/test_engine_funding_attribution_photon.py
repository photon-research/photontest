"""P1-B2.1: per-trade funding attribution (opt-in, additive, byte-identity-preserving).

The portfolio-level funding accrual (3.10, already applied to cash/equity) is ATTRIBUTED to each
trade via new optional fields funding_accrual (signed: longs pay <0, shorts receive >0) and
pnl_incl_funding. The existing `pnl` field, the equity curve, and every other trade field are
left byte-identical, so recon/RealTest parity is unaffected. Attribution is active only when BOTH
attribute_funding_per_trade=True AND funding is actually accruing (a funding_rate matrix exists).
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import _trade_to_v1


def _run_perp_state(*, side="long", rate=0.001, accrue=True, attribute=True,
                    with_funding_matrix=True, d=4):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
    }
    if with_funding_matrix:
        mats["funding_rate"] = np.full((d, n), rate, dtype=np.float64)

    class _S:
        name = "s"; max_positions = 1
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    opts = {"liquidate_on_end": True, "accrue_funding": accrue,
            "attribute_funding_per_trade": attribute, "asset_class": "crypto_linear_perp"}
    return run_simulation(p, selector_mode="realtest", options=opts)


# 1 share @100 held across 4 active bars at rate 0.001 => |funding| = 4 * 100 * 0.001 = 0.40.
_MAG = 4 * 100.0 * 0.001


def _only_trade(st):
    trades = st.trades[0]
    assert len(trades) == 1
    return trades[0]


def test_long_attribution_is_negative_and_matches_magnitude():
    t = _only_trade(_run_perp_state(side="long"))
    assert t["funding_accrual"] == pytest.approx(-_MAG, abs=1e-9)  # long pays
    # price flat => gross pnl ~0 => funding-inclusive pnl == funding
    assert t["pnl_incl_funding"] == pytest.approx(t["pnl"] + t["funding_accrual"], abs=1e-12)
    assert t["pnl_incl_funding"] == pytest.approx(-_MAG, abs=1e-9)


def test_short_attribution_is_positive():
    t = _only_trade(_run_perp_state(side="short"))
    assert t["funding_accrual"] == pytest.approx(+_MAG, abs=1e-9)  # short receives


def test_attribution_sum_reconciles_to_equity_delta():
    # The sum of attributed funding must equal the funding the portfolio actually realized in
    # equity (price flat => the only equity move is funding).
    st = _run_perp_state(side="long")
    total_attributed = sum(t["funding_accrual"] for t in st.trades[0])
    equity_delta = float(st.equity_curves[-1, 0]) - 1000.0
    assert total_attributed == pytest.approx(equity_delta, abs=1e-9)
    assert total_attributed == pytest.approx(-_MAG, abs=1e-9)


def test_byte_identical_equity_and_pnl_when_attribution_toggled():
    on = _run_perp_state(side="long", attribute=True)
    off = _run_perp_state(side="long", attribute=False)
    # equity curve identical (attribution touches no cash/equity math)
    np.testing.assert_array_equal(on.equity_curves, off.equity_curves)
    t_on, t_off = _only_trade(on), _only_trade(off)
    # existing pnl field unchanged; attribution only ADDS fields
    assert t_on["pnl"] == t_off["pnl"]
    assert "funding_accrual" in t_on and "pnl_incl_funding" in t_on
    assert "funding_accrual" not in t_off and "pnl_incl_funding" not in t_off


def test_no_fields_when_attribution_flag_off_by_default():
    t = _only_trade(_run_perp_state(side="long", attribute=False))
    assert "funding_accrual" not in t


def test_tracker_trades_report_analytic_funding_when_requested():
    # Analytic carry uses the same opt-in attribution fields without charging the account.
    n = 1
    d = 4
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, 0] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
        "funding_rate": np.full((d, n), 0.001, dtype=np.float64),
    }

    class _T:
        name = "trk"; max_positions = 1; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"
        is_tracker = True
    p = compile_portfolio([_T()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": True, "accrue_funding": True,
                                 "attribute_funding_per_trade": True})
    t = _only_trade(st)
    assert t.get("tracker") is True
    assert t["funding_accrual"] == pytest.approx(-_MAG)
    assert t["pnl_incl_funding"] == pytest.approx(t["pnl"] - _MAG)
    np.testing.assert_array_equal(st.equity_curves[:, 0], [1000.] * d)


def test_no_fields_when_funding_not_accruing():
    # attribute=True but accrue=False (no funding) => no fields, equity byte-identical to plain off
    t = _only_trade(_run_perp_state(side="long", accrue=False, attribute=True))
    assert "funding_accrual" not in t
    # Attribution cannot make missing perpetual funding data valid.
    with pytest.raises(ValueError, match="funding_rate.*perpetual"):
        _run_perp_state(side="long", accrue=True, attribute=True, with_funding_matrix=False)


def test_result_boundary_preserves_funding_attribution() -> None:
    converted = _trade_to_v1(
        {
            "entry_date": 0,
            "exit_date": 1,
            "symbol_idx": 0,
            "entry_price": 100.0,
            "exit_price": 110.0,
            "shares": 2.0,
            "side": 1,
            "entry_kind": "market",
            "exit_kind": "end_of_data",
            "partial": False,
            "entry_commission": 0.20,
            "exit_commission": 0.55,
            "pnl": 19.25,
            "mae": -4.0,
            "mfe": 24.0,
            "funding_accrual": -0.75,
            "pnl_incl_funding": 18.50,
        },
        ["AAA"],
    )

    assert converted["gross_pnl"] == pytest.approx(20.0)
    assert converted["direct_costs"] == pytest.approx(0.75)
    assert converted["pnl"] == pytest.approx(19.25)
    assert converted["mae_pnl"] == pytest.approx(-4.0)
    assert converted["mfe_pnl"] == pytest.approx(24.0)
    assert converted["entry_kind"] == "market"
    assert converted["exit_kind"] == "end_of_data"
    assert converted["partial"] is False
    assert converted["entry_commission"] == pytest.approx(0.20)
    assert converted["exit_commission"] == pytest.approx(0.55)
    assert converted["funding_accrual"] == pytest.approx(-0.75)
    assert converted["pnl_incl_funding"] == pytest.approx(18.50)


def test_result_boundary_preserves_partial_close_net_of_both_cost_legs() -> None:
    converted = _trade_to_v1(
        {
            "entry_date": 0,
            "exit_date": 1,
            "symbol_idx": 0,
            "entry_price": 100.0,
            "exit_price": 103.0,
            "shares": 4.0,
            "side": 1,
            "partial": True,
            "entry_commission": 1.25,
            "exit_commission": 0.75,
            "pnl": 10.0,
        },
        ["AAA"],
    )

    assert converted["gross_pnl"] == pytest.approx(12.0)
    assert converted["direct_costs"] == pytest.approx(2.0)
    assert converted["pnl"] == pytest.approx(10.0)
    assert converted["partial"] is True


def _result_trade(*, entry_date: int, exit_date: int, bars: int | None) -> dict:
    trade = {
        'entry_date': entry_date,
        'exit_date': exit_date,
        'symbol_idx': 0,
        'entry_price': 100.0,
        'exit_price': 101.0,
        'shares': 1.0,
        'side': 1,
    }
    if bars is not None:
        trade['bars'] = bars
    return trade


def test_result_boundary_same_bar_exit_reports_zero_bars_held() -> None:
    raw = _result_trade(entry_date=4, exit_date=4, bars=0)
    converted = _trade_to_v1(raw, ['AAA'])
    assert raw['bars'] == converted['bars_held'] == 0


def test_result_boundary_two_bar_trade_uses_raw_driver_stat() -> None:
    raw = _result_trade(entry_date=4, exit_date=6, bars=2)
    converted = _trade_to_v1(raw, ['AAA'])
    assert raw['bars'] == converted['bars_held'] == 2


def test_result_boundary_bars_fallback_is_exit_minus_entry() -> None:
    raw = _result_trade(entry_date=4, exit_date=6, bars=None)
    converted = _trade_to_v1(raw, ['AAA'])
    assert converted['bars_held'] == 2


def _run_two_symbols(opts, mats_extra, d=4):
    n = 2
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[0, :] = True
    mats = {
        "O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
        "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, **mats_extra,
    }

    class _S:
        name = "s"; max_positions = 2; side = "long"
        qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"
        entry_limit = None; entry_stop = None; exit_rule = "0"

    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    return run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "account_ledger_audit": True, **opts})


def test_funding_ledger_events_are_per_position():
    # FUND-9: one funding event per held position and bar, as roll and financing
    st = _run_two_symbols({"accrue_funding": True}, {"funding_rate": np.full((4, 2), 0.001)})
    events = [e for e in st.account_ledger_events if e.component == "funding"]
    assert len(events) == 8  # two positions held through four bars
    assert all(e.cash_delta == pytest.approx(-0.1) for e in events)
    owners = {e.transition_id.split(":owner:")[1].split(":component:")[0] for e in events}
    assert owners == {"strategy:0:symbol:0", "strategy:0:symbol:1"}


def test_an_overflowing_funding_sum_never_reaches_the_account():
    # FUND-8: each position's charge is finite, their sum is not; nothing is charged that bar
    rate = np.full((4, 2), 0.001)
    rate[2, :] = 1e306  # 100 x 1e306 = 1e308 per position, 2e308 together
    st = _run_two_symbols({"accrue_funding": True, "attribute_funding_per_trade": True},
                          {"funding_rate": rate})
    assert np.all(np.isfinite(st.equity_curves[:, 0]))
    assert float(st.equity_curves[-1, 0]) == pytest.approx(1000.0 - 6 * 0.1)
    events = [e for e in st.account_ledger_events if e.component == "funding"]
    assert len(events) == 6  # bar 2 leaves no event
    assert all(t["funding_accrual"] == pytest.approx(-0.3) for t in st.trades[0])


def test_an_overflowing_financing_sum_never_reaches_the_account():
    # FUND-8: the same guard on financing interest
    st = _run_two_symbols({"accrue_financing_interest": True, "long_financing_rate_annual": 1e306,
                           "financing_periods_per_year": 1.0}, {})
    assert np.all(np.isfinite(st.equity_curves[:, 0]))
    assert float(st.equity_curves[-1, 0]) == 1000.0
    assert not [e for e in st.account_ledger_events if e.component == "margin_debit"]


def test_ledger_cash_delta_does_not_depend_on_the_python_sum(monkeypatch):
    # FUND-3: CPython 3.12 compensates float sum(); earlier versions do not. The transition's
    # cash delta spells the 3.12 sum out, so a naive builtin cannot change it.
    import photontest.engine.driver_accounting as accounting

    def naive_sum(values, start=0):
        total = start
        for value in values:
            total = total + value
        return total

    monkeypatch.setattr(accounting, "sum", naive_sum, raising=False)
    transition = accounting.LedgerTransition(entries=tuple(
        accounting.LedgerEntry("cash_credit", v) for v in (1e16, 1.0, -1e16)))
    assert transition.cash_delta == 1.0
