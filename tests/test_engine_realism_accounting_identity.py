"""WS3 regression: the cost/realism components (funding, financing, roll, point_value, impact)
each reconcile to the per-bar accounting identity: final equity == initial + sum(realized) +
sum(unrealized) and the named per-trade attribution sums to the equity delta when price is flat.

This is the cross-component guard for WS3.cost — a single edit that breaks reconciliation goes red.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _run(opts, *, closes=(100.0,) * 6, side="long", qty=1.0, mats_extra=None, d=None, capital=1000.0):
    # `capital` must cover the intended notional (shares · price · point_value) so the literal
    # `qty` fills in full; otherwise the engine's buying-power cap silently shrinks qty_out and the
    # per-component value spot-checks no longer reflect the documented economics. The I2 identity
    # helpers hold regardless of the cap — only the value constants depend on a full fill.
    closes = list(closes); d = d or len(closes); n = 1
    C = np.array(closes, dtype=np.float64).reshape(d, n)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": C.copy(), "H": C.copy(), "L": C.copy(), "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 1e6)}
    if mats_extra:
        mats.update(mats_extra)

    class _S:
        name = "s"; max_positions = 1; qty_type = "shares"
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side; _S.quantity = qty
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=capital)
    import pandas as pd
    p.bar_dates = list(pd.date_range("2024-01-01", periods=d))
    # bar_core off: these tests spy on the loop's own per-bar accounting audit
    return run_simulation(p, selector_mode="realtest",
                          options={"liquidate_on_end": True, "bar_core": "off", **opts})


def _assert_cash_marks_identity(st, final_close, *, point_value=1.0, tol=1e-6):
    """I2 (end-state form): cash + Σ_active(shares · final_close · point_value) == final equity.

    SimulationState exposes no per-bar cash history, so this is the end-of-run form of the per-bar
    identity (the strongest directly-checkable form). Active mask + shares are post-final-bar state;
    on a liquidated run all positions are flat so marks == 0 and the check reduces to cash == equity.

    Column convention (verified against driver.py): `equity_curves[:, 0]` is the PORTFOLIO TOTAL
    (`_equity_at_px` writes cash + Σ marks there), and columns 1..S are the per-strategy curves.
    `cash + marks` reconciles to the TOTAL column (0). Exogenous carry (funding/financing/roll) is
    booked to cash and lands on the total but is deliberately excluded from the per-strategy curves,
    so reading the last column would mis-reconcile under carry — the total column is the I2 target.
    """
    cash = float(st.cash[0])
    marks = float(np.nansum(np.where(st.active, st.shares, 0.0) * final_close * point_value))
    eq = float(st.equity_curves[-1, 0])
    assert cash + marks == pytest.approx(eq, abs=max(tol, abs(eq) * 1e-9)), (
        f"I2 broken: cash {cash} + marks {marks} != equity {eq}")


def _assert_trade_pnl_decomposition(st, *, initial=1000.0, tol=1e-6):
    """I2: on a fully-liquidated run, Σ(trade pnl) == per-strategy equity delta.

    Trade pnl is GROSS of exogenous carry (funding/financing/roll hit cash directly and are kept out
    of the trade records), so it reconciles to the PER-STRATEGY curve delta (last column), which is
    likewise built from per-strategy realized + unrealized pnl and excludes that carry. With no carry
    (e.g. the point_value case) the total and per-strategy columns coincide, so this also equals the
    final-equity − initial form the task specifies.
    """
    total_pnl = sum(float(t.get("pnl", 0.0)) for sl in st.trades for t in sl)
    eq_delta = float(st.equity_curves[-1, st.equity_curves.shape[1] - 1]) - initial
    assert total_pnl == pytest.approx(eq_delta, abs=max(tol, abs(eq_delta) * 1e-9)), (
        f"trade-pnl decomposition broken: Σpnl {total_pnl} != eq_delta {eq_delta}")


def test_funding_attribution_sums_to_equity_delta_flat_price():
    # flat price => the ONLY equity move is funding; attributed funding must equal it (WS3.1.a verify).
    fr = np.full((6, 1), 0.001)
    st = _run({"accrue_funding": True, "attribute_funding_per_trade": True},
              mats_extra={"funding_rate": fr})
    attributed = sum(t.get("funding_accrual", 0.0) for t in st.trades[0])
    eq_delta = float(st.equity_curves[-1, 0]) - 1000.0
    assert attributed == pytest.approx(eq_delta, abs=1e-9)


def test_point_value_preserves_identity():
    # with point_value, final equity == initial + realized round-trip pnl AND the cash/marks +
    # trade-pnl-decomposition identities hold (liquidated => marks==0, cash==equity).
    # capital must cover 1 sh * 100 * 50 = 5000 notional so the literal 1-share qty fills in full.
    closes = [100.0, 101.0, 102.0, 102.0, 102.0, 102.0]
    cap = 100_000.0
    st = _run({"point_value": 50.0}, closes=closes, capital=cap)
    assert float(st.equity_curves[-1, 0]) == pytest.approx(cap + 100.0, rel=1e-9)  # 2pt*1sh*50
    _assert_cash_marks_identity(st, closes[-1], point_value=50.0)
    _assert_trade_pnl_decomposition(st, initial=cap)


def test_rt_margin_and_financing_reconcile():
    # Explicit position-value financing reduces equity by exactly the per-bar charge.
    st = _run({"accrue_financing_interest": True, "long_financing_rate_annual": .252, "financing_periods_per_year": 252.0})
    # 1 sh @100 held 6 active bars * 100 * 0.001 = 0.60 cost
    assert float(st.equity_curves[-1, 0]) == pytest.approx(1000.0 - 0.60, abs=1e-6)


def test_roll_cost_bps_and_matrix_reconcile():
    # capital must cover 100 sh * 100 = 10_000 notional so all 100 shares fill (else the buying-power
    # cap shrinks qty_out and the roll charge scales down with it).
    roll = np.zeros((6, 1)); roll[3, 0] = 0.4
    cap = 100_000.0
    st = _run(
        {},  # ROLL-3: unset is the 1x scale (0.0 would switch rolls off)
        qty=100.0,
        mats_extra={
            "futures_roll_cost": roll,
            "roll_cost_policy": "apply",
            "roll_cost_source": "accounting_identity_fixture",
        },
        capital=cap,
    )
    # long pays 0.4*100 = $40 once
    assert float(st.equity_curves[-1, 0]) == pytest.approx(cap - 40.0, abs=1e-6)
    _assert_cash_marks_identity(st, 100.0)
    _assert_trade_pnl_decomposition(st, initial=cap)


def test_impact_only_reduces_equity_never_injects_nan():
    st = _run({"impact_model": "sqrt", "impact_model_coef": 0.1}, qty=10.0)
    assert np.all(np.isfinite(st.equity_curves))
    assert float(st.equity_curves[-1, 0]) <= 1000.0
    _assert_cash_marks_identity(st, 100.0)


# --- P1.2 (b): the per-bar audit's side (2) is INDEPENDENT (non-tautological) under each
# exogenous flow. Today side (2) is GATED OFF whenever any carry/cash flow is active (it
# degrades to init=equity, realized=0, unrealized=0 -> init+0+0==equity trivially), so a
# misbooked flow is NOT caught. After the fix, a single cumulative sign-correct exogenous-carry
# accumulator is folded into side (2) so the identity holds AND stays falsifiable. ---

import photontest.engine.driver as _drv  # noqa: E402


def _spy_side2_args(monkeypatch):
    """Install a spy over the per-bar audit; return a list of every call's kwargs.

    The spy calls through to the real helper (so the identity is still enforced), and also
    records the exact side-(2) terms the driver passed. We then assert the terms are the REAL
    reconstruction under an exogenous flow, not the trivially-consistent gate.
    """
    calls: list[dict] = []
    orig = _drv.audit_accounting_identity

    def _spy(*, bar_index, cash, marks, equity, initial_capital, realized, unrealized):
        calls.append(dict(bar_index=bar_index, cash=cash, marks=marks, equity=equity,
                          initial_capital=initial_capital, realized=realized, unrealized=unrealized))
        return orig(bar_index=bar_index, cash=cash, marks=marks, equity=equity,
                    initial_capital=initial_capital, realized=realized, unrealized=unrealized)

    monkeypatch.setattr(_drv, "audit_accounting_identity", _spy)
    return calls


def _assert_side2_non_tautological(calls, *, initial):
    """Side (2) must be a genuine reconstruction on the held bars, not the gate-off form.

    The gate-off form passes initial_capital==equity, realized==0, unrealized==0 on EVERY
    audited bar. A real reconstruction must, on at least one bar with an open position, have
    initial_capital pinned to the real init AND a non-zero unrealized (price moves while held),
    AND side (2) (init+realized+unrealized) must equal equity to tight tol on every bar.
    """
    assert calls, "audit was never called"
    tol = 1e-6
    saw_real_init = False
    saw_nonzero_pnl = False
    for c in calls:
        s2 = c["initial_capital"] + c["realized"] + c["unrealized"]
        assert abs(s2 - c["equity"]) <= tol * max(1.0, abs(c["equity"])), (
            f"side (2) broke at bar {c['bar_index']}: {s2} != {c['equity']}")
        if abs(c["initial_capital"] - initial) <= tol * max(1.0, abs(initial)):
            saw_real_init = True
        if abs(c["realized"]) > tol or abs(c["unrealized"]) > tol:
            saw_nonzero_pnl = True
    assert saw_real_init, (
        "side (2) was gated OFF (init==equity on every bar) -> tautological, "
        "cannot catch a misbooked exogenous flow")
    assert saw_nonzero_pnl, (
        "side (2) carried no realized/unrealized P&L -> degenerate (gate-off) decomposition")


def _flat_then_drift_closes():
    # held position with price drift so unrealized P&L is non-zero while a flow accrues
    return [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]


def test_side2_independent_under_funding(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    fr = np.full((6, 1), 0.001)
    _run({"accrue_funding": True}, closes=_flat_then_drift_closes(),
         mats_extra={"funding_rate": fr}, capital=100_000.0)
    _assert_side2_non_tautological(calls, initial=100_000.0)


def test_side2_independent_under_financing(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    _run({"accrue_financing_interest": True, "long_financing_rate_annual": .252, "financing_periods_per_year": 252.0},
         closes=_flat_then_drift_closes(), capital=100_000.0)
    _assert_side2_non_tautological(calls, initial=100_000.0)


def test_side2_independent_under_dividends(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    div = np.zeros((6, 1)); div[2, 0] = 0.5; div[4, 0] = 0.5
    # DIV-9: dividends need the corporate-action policy, or the matrix is ignored
    st = _run({"corporate_action_policy": "separate_actions"}, closes=_flat_then_drift_closes(),
              mats_extra={"dividends": div}, capital=100_000.0)
    _assert_side2_non_tautological(calls, initial=100_000.0)
    plain = _run({}, closes=_flat_then_drift_closes(), capital=100_000.0)
    assert float(st.equity_curves[-1, 0] - plain.equity_curves[-1, 0]) == pytest.approx(1.0)


def test_side2_independent_under_roll(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    roll = np.zeros((6, 1)); roll[3, 0] = 0.4
    _run({}, closes=_flat_then_drift_closes(), qty=100.0,
         mats_extra={
             "futures_roll_cost": roll,
             "roll_cost_policy": "apply",
             "roll_cost_source": "accounting_identity_fixture",
         }, capital=1_000_000.0)
    _assert_side2_non_tautological(calls, initial=1_000_000.0)


def test_side2_independent_under_cash_in_out(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    cio = np.zeros(6); cio[2] = 5_000.0; cio[4] = -2_000.0
    fio = np.zeros(6); fio[3] = 100.0
    _run({}, closes=_flat_then_drift_closes(),
         mats_extra={"cash_in_out": cio, "fees_in_out": fio}, capital=100_000.0)
    _assert_side2_non_tautological(calls, initial=100_000.0)


def test_side2_independent_under_combined_flows(monkeypatch):
    # ALL flows active at once: funding + financing + dividends + roll + cash/fees. Side (2) must
    # still reconcile to equity on every bar AND remain non-tautological.
    calls = _spy_side2_args(monkeypatch)
    fr = np.full((6, 1), 0.001)
    div = np.zeros((6, 1)); div[2, 0] = 0.5
    roll = np.zeros((6, 1)); roll[3, 0] = 0.4
    cio = np.zeros(6); cio[1] = 3_000.0
    fio = np.zeros(6); fio[4] = 50.0
    flows = {"accrue_funding": True, "accrue_financing_interest": True, "long_financing_rate_annual": .252,
             "financing_periods_per_year": 252.0}
    mats = {
        "funding_rate": fr,
        "futures_roll_cost": roll,
        "roll_cost_policy": "apply",
        "roll_cost_source": "accounting_identity_fixture",
        "cash_in_out": cio,
        "fees_in_out": fio,
    }
    # DIV-9: dividends need the corporate-action policy, or the matrix is ignored
    st = _run({**flows, "corporate_action_policy": "separate_actions"},
              closes=_flat_then_drift_closes(), qty=100.0,
              mats_extra={**mats, "dividends": div}, capital=1_000_000.0)
    _assert_side2_non_tautological(calls, initial=1_000_000.0)
    no_div = _run(flows, closes=_flat_then_drift_closes(), qty=100.0, mats_extra=mats,
                  capital=1_000_000.0)
    assert float(st.equity_curves[-1, 0] - no_div.equity_curves[-1, 0]) == pytest.approx(50.0)


def test_accounting_audit_reconstructs_non_shared_cash_when_allocations_cover_initial(monkeypatch):
    calls = _spy_side2_args(monkeypatch)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(
            {"accounting_audit": True, "shared_cash": False},
            closes=_flat_then_drift_closes(),
            capital=100_000.0,
        )

    assert calls
    assert not any("side2 degraded" in str(item.message) for item in caught)
    _assert_side2_non_tautological(calls, initial=100_000.0)


def test_non_shared_side2_stays_independent_with_fees_funding_and_balance_interest(monkeypatch):
    calls = _spy_side2_args(monkeypatch)
    funding = np.full((6, 1), 0.001)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(
            {
                "accounting_audit": True,
                "shared_cash": False,
                "accrue_funding": True,
                "account_interest_model": "balances_v1",
                "cash_interest_rate_annual": 0.252,
                "fee_model": "commission",  # the fee is charged (under price_impact it was ignored; now refused)
                "commission_fixed": 1.0,
            },
            closes=_flat_then_drift_closes(),
            qty=100.0,
            mats_extra={"funding_rate": funding},
            capital=100_000.0,
        )

    assert not any("side2 degraded" in str(item.message) for item in caught)
    _assert_side2_non_tautological(calls, initial=100_000.0)


def test_audit_fail_closed_under_exogenous_carry(monkeypatch):
    # End-to-end fail-closed on the carry path: corrupt the recorded equity by a fixed offset
    # while a flow is active and assert the default-ON per-bar audit RAISES (side (1) cash+marks
    # diverges). Complements the side-(2) non-tautology tests above: together they prove the audit
    # is live AND falsifiable when exogenous flows are present.
    orig = _drv.audit_accounting_identity

    def _corrupt(*, bar_index, cash, marks, equity, initial_capital, realized, unrealized):
        return orig(bar_index=bar_index, cash=cash, marks=marks, equity=equity + 1000.0,
                    initial_capital=initial_capital, realized=realized, unrealized=unrealized)

    monkeypatch.setattr(_drv, "audit_accounting_identity", _corrupt)
    fr = np.full((6, 1), 0.001)
    with pytest.raises(_drv.AccountingIdentityViolation):
        _run({"accrue_funding": True}, closes=_flat_then_drift_closes(),
             mats_extra={"funding_rate": fr}, capital=100_000.0)


def test_multi_asset_spill_and_exit_cap_identity():
    # 2-symbol case: symbol A spills an entry remainder across bars; both exit later and an exit can
    # hit the exit-side cap. Assert the end-state cash/marks + trade-pnl identities hold and nothing
    # leaks (I2 multi-asset — the original fixture had zero multi-asset / exit-cap coverage).
    d, n = 12, 2
    C = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True; entry[0, 1] = True
    mats = {"O": C.copy(), "H": C + 1.0, "L": C - 1.0, "C": C.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 2000.0)}

    class _S:
        name = "s"; side = "long"; max_positions = 2; qty_type = "shares"; quantity = 1000.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = "150"; entry_stop = None
        exit_rule = "BarsHeld>=3"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False},
                          initial_capital=1e8)
    st = run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "max_volume_participation": 0.1, "volume_overflow": "spill",
        "exit_volume_participation": 0.1, "entry_order_days": 50})
    _assert_cash_marks_identity(st, 100.0)
    _assert_trade_pnl_decomposition(st, initial=1e8)
    assert np.all(np.isfinite(st.equity_curves))
