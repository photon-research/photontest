"""P2.1: money/control option coercion in validate_photon_options fails closed
under ``strict_exceptions`` (not only under the explicit ``strict=True`` param).

Today validate_photon_options is called WITHOUT strict at the run boundary
(run.py: ``validate_photon_options(options)``), so even with
``strict_exceptions=True`` set in the options dict, malformed money/control
values silently coerce to 0 / inf / fallback. These tests pin the fail-closed
contract:

* with ``strict_exceptions=True`` malformed commission/fee/cap/order-day values
  RAISE (TypeError/ValueError) instead of silently falling back;
* the non-strict default stays permissive but EMITS a (counted) warning rather
  than swallowing silently;
* a genuine non-coercion bug (e.g. ``float()`` raising ``KeyError``) propagates
  and is never swallowed by the coercion catch (narrowed ``except``).
"""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.options import validate_photon_options


class _ExplodingFloat:
    """A value whose ``float()`` raises a NON-coercion error (KeyError),
    simulating a genuine upstream bug that must not be swallowed."""

    def __float__(self):  # noqa: D401 - test helper
        raise KeyError("genuine non-coercion bug during option coercion")


class _ExplodingInt:
    """A value whose ``int()`` raises a NON-coercion error (KeyError).
    int() never calls __float__, so the int-coercion paths must surface this
    through __index__ to prove the narrowed except does not swallow it."""

    def __index__(self):  # noqa: D401 - test helper
        raise KeyError("genuine non-coercion bug during option coercion")


# --- strict_exceptions drives fail-closed money/control coercion ------------

@pytest.mark.parametrize(
    "opt,bad",
    [
        ("commission_fixed", "garbage"),   # bps via _as_nonneg_bps
        ("entry_fee_rate", "garbage"),
        ("exit_fee_rate", "garbage"),
        ("min_free_cash", "garbage"),
        ("slippage_bps", "garbage"),
    ],
)
def test_strict_exceptions_raises_on_malformed_bps(opt, bad):
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"strict_exceptions": True, opt: bad})


@pytest.mark.parametrize(
    "opt,bad",
    [
        ("entry_order_days", "garbage"),
        ("max_same_cat", "garbage"),
        ("max_new_entries", "garbage"),
        ("max_new_entries_per_strategy", "garbage"),
    ],
)
def test_strict_exceptions_raises_on_malformed_int_control(opt, bad):
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"strict_exceptions": True, opt: bad})


def test_strict_exceptions_raises_on_malformed_qty_round_step():
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"strict_exceptions": True, "qty_round_step": "garbage"})


def test_strict_exceptions_raises_on_malformed_cap():
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"strict_exceptions": True, "max_invested": "garbage"})


def test_strict_param_still_raises_independently_of_strict_exceptions():
    # The explicit strict=True structural contract is unchanged.
    with pytest.raises((TypeError, ValueError)):
        validate_photon_options({"commission_fixed": "garbage"}, strict=True)


def test_strict_exceptions_rejects_unknown_option_keys():
    with pytest.raises(ValueError, match="Unknown photon option keys"):
        validate_photon_options(
            {"strict_exceptions": True, "comission_rate": 10.0}
        )


def test_strict_exceptions_rejects_unknown_selector_mode():
    with pytest.raises(ValueError, match="selector_mode"):
        validate_photon_options(
            {"strict_exceptions": True, "selector_mode": "reeltest"}
        )


@pytest.mark.parametrize(
    "opt,bad",
    [
        ("impact_model", "quadratic"),
        ("working_order_priority", "random"),
        ("qty_round_mode", "nearest_tick"),
        ("statsgroup_exited_this_bar_mode", "maybe"),
        ("max_same_symbol_mode", "per_side"),
    ],
)
def test_strict_exceptions_rejects_invalid_execution_or_allocation_enum(opt, bad):
    with pytest.raises(ValueError, match=opt):
        validate_photon_options({"strict_exceptions": True, opt: bad})


def test_malformed_case_variant_of_realtest_margin_alias_is_rejected():
    with pytest.raises(ValueError, match="MarginIntPct"):
        validate_photon_options({"marginintpct": 25.2})


def test_public_run_backtest_rejects_empty_strategy_collection():
    frame = pd.DataFrame(
        {
            "open": [1.0, 1.1],
            "high": [1.0, 1.1],
            "low": [1.0, 1.1],
            "close": [1.0, 1.1],
            "volume": [100.0, 100.0],
        },
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    with pytest.raises(ValueError, match="at least one strategy"):
        run_backtest([], frame)


# --- non-strict stays permissive but is NOT silent --------------------------

def test_nonstrict_coerces_but_warns_not_silent():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = validate_photon_options({"commission_fixed": "garbage"})
    assert out["commission_fixed"] == 0.0
    assert len(caught) >= 1, "non-strict malformed coercion must warn, not swallow silently"


def test_nonstrict_int_control_coerces_but_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = validate_photon_options({"max_same_cat": "garbage"})
    assert out["max_same_cat"] == 0
    assert len(caught) >= 1


@pytest.mark.parametrize("options", [
    {"comission_rate": 10.0},
    {"strict_exceptions": False, "comission_rate": 10.0},
])
def test_default_rejects_unknown_option_keys(options):
    with pytest.raises(ValueError, match="Unknown photon option keys.*comission_rate"):
        validate_photon_options(options)


def test_nonstrict_unknown_selector_mode_falls_back_with_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = validate_photon_options({"selector_mode": "reeltest"})
    assert out["selector_mode"] == "sequential"
    assert any("selector_mode" in str(item.message) for item in caught)


# --- genuine non-coercion bug must propagate (narrowed except) --------------

def test_nonfloat_coercion_bug_propagates_bps_path():
    with pytest.raises(KeyError, match="genuine non-coercion bug"):
        validate_photon_options({"commission_fixed": _ExplodingFloat()})


def test_nonfloat_coercion_bug_propagates_int_control_path():
    with pytest.raises(KeyError, match="genuine non-coercion bug"):
        validate_photon_options({"max_new_entries": _ExplodingInt()})


def test_nonfloat_coercion_bug_propagates_cap_path():
    with pytest.raises(KeyError, match="genuine non-coercion bug"):
        validate_photon_options({"max_invested": _ExplodingFloat()})


def test_nonfloat_coercion_bug_propagates_qty_round_step_path():
    with pytest.raises(KeyError, match="genuine non-coercion bug"):
        validate_photon_options({"qty_round_step": _ExplodingFloat()})
