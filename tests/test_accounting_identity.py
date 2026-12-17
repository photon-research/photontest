"""WS1.2 / Invariant I2: per-bar INDEPENDENT accounting identity, fail-closed.

cash + Σ(side·shares·px) == equity  AND  init + Σ realized + Σ unrealized == equity.
The negative tests below deliberately misbook a term and assert the audit RAISES.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.driver import (
    AccountingIdentityViolation, audit_accounting_identity,
)


def _multi_asset_df(d: int = 30, syms=("AAA", "BBB")) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=d, freq="D")
    rows = []
    for s_i, sym in enumerate(syms):
        base = 50.0 + 10.0 * s_i
        for i, dt in enumerate(dates):
            c = base + np.sin(i / 3.0 + s_i) * 3.0 + i * 0.1
            rows.append((dt, sym, c - 0.2, c + 0.6, c - 0.6, c, 1_000_000.0))
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def _strat() -> AdvancedStrategy:
    return AdvancedStrategy(name="ident", side="long", entry_setup="C > C[1]",
                            exit_rule="bars_held >= 3", max_positions=2,
                            qty_type="percent", quantity=0.4)


# slippage/fees are ENGINE options (not strategy ctor kwargs): a costed run so the
# audit genuinely exercises commission/slippage on side (1) vs side (2).
_COSTS = {"slippage_bps": 5.0, "fee_bps": 2.0}


def test_accounting_audit_passes_on_costed_multi_asset_run():
    # Real costed run with default-ON audit: every bar reconciles or it would raise.
    res = run_backtest([_strat()], _multi_asset_df(), initial_capital=1_000_000.0,
                       options={"accounting_audit": True, **_COSTS})
    result = res[0] if isinstance(res, list) else res
    curve = result["portfolio_equity_curve"]
    assert curve and all(np.isfinite(curve))


# --- Direct, white-box tests of the INDEPENDENT audit helper (the real teeth) ---

def _good_terms():
    # cash + marks == equity ; init + realized + unrealized == equity ; all consistent.
    cash = 600_000.0
    marks = 400_000.0            # Σ(side·shares·px_close)
    equity = cash + marks        # 1_000_000
    init = 1_000_000.0
    realized = 5_000.0
    unrealized = marks - (init - cash + realized)  # makes init+realized+unrealized == equity
    return dict(cash=cash, marks=marks, equity=equity,
                initial_capital=init, realized=realized, unrealized=unrealized)


def test_helper_passes_on_consistent_books():
    audit_accounting_identity(bar_index=7, **_good_terms())  # must NOT raise


def test_helper_raises_when_cash_is_misbooked():
    t = _good_terms(); t["cash"] += 1234.0  # cash too high -> side (1) breaks
    with pytest.raises(AccountingIdentityViolation, match="bar 7"):
        audit_accounting_identity(bar_index=7, **t)


def test_helper_raises_when_a_position_mark_is_misbooked():
    t = _good_terms(); t["marks"] -= 500.0  # a mark dropped -> side (1) breaks
    with pytest.raises(AccountingIdentityViolation):
        audit_accounting_identity(bar_index=3, **t)


def test_helper_raises_when_commission_realized_pnl_is_misbooked():
    # realized_pnl forgot to subtract a commission -> side (2) breaks vs equity.
    t = _good_terms(); t["realized"] += 42.0
    with pytest.raises(AccountingIdentityViolation):
        audit_accounting_identity(bar_index=11, **t)


def test_helper_raises_when_unrealized_is_misbooked():
    t = _good_terms(); t["unrealized"] -= 7.5  # partial-exit / m2m mis-mark -> side (2) breaks
    with pytest.raises(AccountingIdentityViolation):
        audit_accounting_identity(bar_index=2, **t)


# --- P1.2 (a): non-finite on ANY side must HARD-FAIL (raise), not silently skip ---

@pytest.mark.parametrize("field", ["cash", "marks", "equity", "realized", "unrealized"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_helper_hard_fails_on_non_finite_any_side(field, bad):
    # A NaN/Inf on cash/marks/equity/realized/unrealized means the books are corrupt; the
    # audit must RAISE (fail-closed), never skip the side and let a poisoned curve through.
    t = _good_terms(); t[field] = float(bad)
    with pytest.raises(AccountingIdentityViolation, match="non-finite"):
        audit_accounting_identity(bar_index=5, **t)


# --- End-to-end: a deliberately corrupted run must raise through the real path ---

def test_corrupted_equity_curve_raises_via_real_audit(monkeypatch):
    # Force a booking corruption inside the engine (overstate recorded equity by a
    # fixed offset) and assert the default-ON audit catches it at run time.
    import photontest.engine.driver as drv
    orig = drv.audit_accounting_identity

    def _spy(*, bar_index, cash, marks, equity, initial_capital, realized, unrealized):
        # Corrupt the recorded equity the audit is asked to reconcile.
        return orig(bar_index=bar_index, cash=cash, marks=marks,
                    equity=equity + 1000.0, initial_capital=initial_capital,
                    realized=realized, unrealized=unrealized)

    monkeypatch.setattr(drv, "audit_accounting_identity", _spy)
    with pytest.raises(AccountingIdentityViolation):
        # bar_core off: the spy corrupts the loop's own audit call
        run_backtest([_strat()], _multi_asset_df(), initial_capital=1_000_000.0,
                     options={"accounting_audit": True, "bar_core": "off", **_COSTS})


def test_accounting_audit_default_on_and_opt_out_runs():
    df = _multi_asset_df()
    res_default = run_backtest([_strat()], df, initial_capital=1_000_000.0,
                               options=dict(_COSTS))  # default ON
    res_off = run_backtest([_strat()], df, initial_capital=1_000_000.0,
                           options={"accounting_audit": False, **_COSTS})
    r0 = res_default[0] if isinstance(res_default, list) else res_default
    r1 = res_off[0] if isinstance(res_off, list) else res_off
    # Opt-out must not change numbers (audit is a read-only check).
    np.testing.assert_allclose(r0["portfolio_equity_curve"], r1["portfolio_equity_curve"], rtol=0, atol=1e-9)
