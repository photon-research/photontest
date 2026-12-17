"""RealTest-named percent rates always use calendar balance accounting."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def _run(opts, *, side="long", d=4):
    n = 1
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}

    class _S:
        name = "s"; max_positions = 1; qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    import pandas as pd
    p.bar_dates = list(pd.date_range("2024-01-01", periods=d))
    return float(run_simulation(p, selector_mode="realtest",
                                options={"liquidate_on_end": True, **opts}).equity_curves[-1, 0])


def test_account_type_normalizes():
    out = validate_photon_options({"AccountType": "Margin"})
    assert out["account_type"] == "margin"
    assert validate_photon_options({})["account_type"] == "cash"


def test_margin_int_pct_maps_to_borrowed_cash_rate():
    out = validate_photon_options({"AccountType": "Margin", "MarginIntPct": 25.2})
    assert out["account_interest_model"] == "balances_v1"
    assert out.get("accrue_financing_interest") is not True
    assert out["margin_interest_rate_annual"] == pytest.approx(.252)


def test_rt_naming_equivalent_to_native_balance_margin():
    # A fully funded long has no debt, so native balance margin charges nothing.
    rt = _run({"AccountType": "Margin", "MarginIntPct": 25.2})
    native = _run({"account_interest_model": "balances_v1", "margin_interest_rate_annual": .252})
    assert rt == native == 1000.


def test_short_loan_int_pct_maps_to_balance_short_borrow():
    rt = _run({"ShortLoanIntPct": 25.2}, side="short")
    native = _run({"account_interest_model": "balances_v1", "short_borrow_interest_rate_annual": .252}, side="short")
    assert rt == native == pytest.approx(1000. - 100 * .252 * 3 / 365.25)


def test_cash_account_does_not_accrue_margin_financing():
    # AccountType=Cash (default) must NOT turn on margin financing from MarginIntPct alone.
    cash = _run({"AccountType": "Cash", "MarginIntPct": 25.2}, side="long")
    assert cash == pytest.approx(1000.0)


def test_native_balance_keys_take_precedence_when_both_given():
    out = validate_photon_options({"AccountType": "Margin", "MarginIntPct": 99.,
                                   "margin_interest_rate_annual": .10})
    assert out["margin_interest_rate_annual"] == .10
    assert "long_financing_rate_annual" not in out


def test_credit_aliases_select_balance_model():
    out = validate_photon_options({"CashIntPct": 5., "ShortPrcdsIntPct": 3.})
    assert out["account_interest_model"] == "balances_v1"
    assert out["cash_interest_rate_annual"] == .05
    assert out["short_proceeds_interest_rate_annual"] == .03
    assert out.get("accrue_financing_interest") is not True


def test_credit_rate_increases_equity():
    credited = _run({"CashIntPct": 5.})
    assert credited == pytest.approx(1000 + 900 * ((1 + .05 / 365.25)**3 - 1))


def test_explicit_balance_interest_model_normalizes_credit_rates():
    out = validate_photon_options(
        {
            "account_interest_model": "balances_v1",
            "CashIntPct": 5.0,
            "ShortPrcdsIntPct": 3.0,
        },
        strict=True,
    )

    assert out["account_interest_model"] == "balances_v1"
    assert out["cash_interest_rate_annual"] == pytest.approx(0.05)
    assert out["short_proceeds_interest_rate_annual"] == pytest.approx(0.03)


def test_explicit_balance_interest_model_credits_idle_cash_end_to_end():
    credited = _run(
        {
            "account_interest_model": "balances_v1",
            "CashIntPct": 25.2,
        },
        side="long",
    )

    expected_credit = 900.0 * ((1 + .252 / 365.25)**3 - 1)
    assert credited == pytest.approx(1_000.0 + expected_credit, abs=1e-9)


def test_short_proceeds_credit_is_separate_from_ordinary_cash_interest():
    credited = _run(
        {
            "account_interest_model": "balances_v1",
            "ShortPrcdsIntPct": 25.2,
        },
        side="short",
    )

    assert credited == pytest.approx(1000 + 100 * .252 * 3 / 365.25, abs=1e-9)


def test_ordinary_cash_interest_excludes_segregated_short_proceeds():
    credited = _run(
        {
            "account_interest_model": "balances_v1",
            "CashIntPct": 25.2,
        },
        side="short",
    )

    expected_credit = 1_000.0 * ((1 + .252 / 365.25)**3 - 1)
    assert credited == pytest.approx(1_000.0 + expected_credit, abs=1e-9)


def test_balance_model_debit_aliases_do_not_enable_legacy_financing_loop():
    out = validate_photon_options(
        {
            "account_interest_model": "balances_v1",
            "AccountType": "Margin",
            "MarginIntPct": 25.2,
            "ShortLoanIntPct": 12.6,
        },
        strict=True,
    )

    assert out["margin_interest_rate_annual"] == pytest.approx(0.252)
    assert out["short_borrow_interest_rate_annual"] == pytest.approx(0.126)
    assert "long_financing_rate_annual" not in out
    assert out.get("accrue_financing_interest") is not True


def test_unknown_account_interest_model_fails_closed_in_strict_mode():
    with pytest.raises(ValueError, match="account_interest_model"):
        validate_photon_options(
            {"account_interest_model": "mystery"},
            strict=True,
        )


def test_absent_and_explicitly_off_interest_models_are_normalization_identical():
    bare = validate_photon_options({})
    explicit_off = validate_photon_options({"account_interest_model": "off"})

    assert bare == explicit_off
    assert "account_interest_model" not in bare


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cash_interest_rate_annual", -0.01),
        ("short_proceeds_interest_rate_annual", float("nan")),
        ("margin_interest_rate_annual", float("inf")),
        ("financing_periods_per_year", 0.0),
    ],
)
def test_invalid_balance_interest_rates_fail_closed_in_strict_mode(key, value):
    with pytest.raises(ValueError, match=key):
        validate_photon_options(
            {
                "account_interest_model": "balances_v1",
                key: value,
            },
            strict=True,
        )


@pytest.mark.parametrize("via", ["validate", "run"])
def test_balance_and_financing_interest_together_are_refused(via):
    """FUND-1: balances_v1 and per-position financing would both charge a long's margin (twice,
    both booked as margin_interest_debit), so the combination is refused."""
    opts = {"account_interest_model": "balances_v1", "margin_interest_rate_annual": 0.08,
            "accrue_financing_interest": True, "long_financing_rate_annual": 0.08}
    with pytest.raises(ValueError, match="accrue_financing_interest"):
        if via == "validate":
            validate_photon_options(opts)
        else:
            _run(opts)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("value", [0., 252., -1., float("nan")])
def test_balance_model_refuses_any_financing_divisor(strict, value):
    with pytest.raises(ValueError, match="financing_periods_per_year.*calendar"):
        validate_photon_options({"CashIntPct": 5., "financing_periods_per_year": value}, strict=strict)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_direct_simulation_refuses_balance_financing_divisor(bar_core):
    with pytest.raises(ValueError, match="financing_periods_per_year.*calendar"):
        _run({"CashIntPct": 5., "financing_periods_per_year": 252., "bar_core": bar_core})


@pytest.mark.parametrize("value", [0., -1., float("nan"), "daily"])
def test_invalid_position_financing_divisor_warns_or_fails_closed(value):
    """The per-position financing divisor is validated: strict raises; otherwise a
    warning names the fallback (the test timeframe's bars per year)."""
    opts = {"accrue_financing_interest": True, "long_financing_rate_annual": 0.08,
            "financing_periods_per_year": value}
    with pytest.raises(ValueError, match="financing_periods_per_year"):
        validate_photon_options(opts, strict=True)
    with pytest.warns(UserWarning, match="financing_periods_per_year"):
        out = validate_photon_options(opts)
    assert "financing_periods_per_year" not in out
    assert validate_photon_options({**opts, "financing_periods_per_year": "504"})[
        "financing_periods_per_year"] == 504.0
