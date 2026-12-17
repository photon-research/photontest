from __future__ import annotations

from decimal import Decimal
import math

import numpy as np
import pytest

from photontest.realtest_evaluation import (
    TradeNormalizationError,
    normalize_photontest_trades_from_results,
)


def _results(value=12.5, *, field: str = "pnl"):
    return [
        {
            "strategy_name": "Probe",
            "trades": [
                {
                    "symbol": "AAA",
                    "side": "long",
                    "entry_date": "2026-01-02",
                    "exit_date": "2026-01-03",
                    field: value,
                    "private_payload": "must-not-leak",
                }
            ],
        }
    ]


@pytest.mark.parametrize(
    "bad_value",
    [None, "", "not-a-number", float("nan"), float("inf"), -float("inf")],
)
def test_selected_pnl_rejects_missing_null_nonnumeric_and_nonfinite(bad_value) -> None:
    results = _results()
    if bad_value is None:
        del results[0]["trades"][0]["pnl"]
    else:
        results[0]["trades"][0]["pnl"] = bad_value
    with pytest.raises(TradeNormalizationError, match="selected PnL field 'pnl'"):
        normalize_photontest_trades_from_results(results)


def test_mixed_present_and_missing_selected_pnl_fails_instead_of_partial_zero() -> None:
    results = _results(1.25)
    results[0]["trades"].append(
        {
            "symbol": "BBB",
            "side": "short",
            "entry_date": "2026-01-04",
            "exit_date": "2026-01-05",
        }
    )
    with pytest.raises(TradeNormalizationError) as exc_info:
        normalize_photontest_trades_from_results(results)
    assert exc_info.value.trade_index == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0.0),
        (-0.0, -0.0),
        (Decimal("12.125"), 12.125),
        (np.float32(3.5), 3.5),
        (np.int64(7), 7.0),
        (Decimal("1e-10000"), 0.0),
    ],
)
def test_selected_pnl_accepts_finite_numeric_values_at_float_schema_boundary(
    value, expected: float
) -> None:
    normalized = normalize_photontest_trades_from_results(_results(value))
    actual = float(normalized.iloc[0]["pnl"])
    assert actual == expected
    if isinstance(value, float) and value == 0.0:
        assert math.copysign(1.0, actual) == math.copysign(1.0, value)


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        pytest.param(10**10000, id="huge_integer_float_overflow"),
        np.float64(np.inf),
    ],
)
def test_selected_pnl_rejects_boolean_decimal_nonfinite_and_float_overflow(
    bad_value,
) -> None:
    with pytest.raises(TradeNormalizationError):
        normalize_photontest_trades_from_results(_results(bad_value))


def test_default_and_funding_selected_pnl_preserve_exact_selected_value() -> None:
    results = _results(4.25)
    results[0]["trades"][0]["pnl_incl_funding"] = Decimal("3.75")
    assert normalize_photontest_trades_from_results(results).iloc[0]["pnl"] == 4.25
    assert (
        normalize_photontest_trades_from_results(
            results, pnl_field="pnl_incl_funding"
        ).iloc[0]["pnl"]
        == 3.75
    )


def test_invalid_selected_pnl_error_has_bounded_redacted_context() -> None:
    results = _results("secret-number")
    results[0]["strategy_name"] = "S" * 500
    results[0]["trades"][0]["symbol"] = "Y" * 500
    with pytest.raises(TradeNormalizationError) as exc_info:
        normalize_photontest_trades_from_results(results)
    error = exc_info.value
    assert error.field == "pnl"
    assert error.result_index == 0
    assert error.trade_index == 0
    assert len(error.strategy) <= 80
    assert len(error.symbol) <= 80
    assert "must-not-leak" not in str(error)
    assert "private_payload" not in str(error)


@pytest.mark.parametrize("invalid_field", [None, "", "   "])
def test_selected_pnl_field_must_be_a_nonempty_string(invalid_field) -> None:
    with pytest.raises(TradeNormalizationError, match="nonempty string"):
        normalize_photontest_trades_from_results(  # type: ignore[arg-type]
            _results(), pnl_field=invalid_field
        )


def test_selected_field_error_context_is_bounded_and_control_sanitized() -> None:
    field = "pnl\n" + ("X" * 200) + "DO_NOT_LOG_TAIL"
    with pytest.raises(TradeNormalizationError) as exc_info:
        normalize_photontest_trades_from_results(_results(), pnl_field=field)
    error = exc_info.value
    assert len(error.field) <= 80
    assert "\n" not in error.field
    assert "DO_NOT_LOG_TAIL" not in str(error)
    assert len(str(error)) < 400


def test_non_mapping_trade_row_is_invalid() -> None:
    with pytest.raises(TradeNormalizationError, match="trade row must be a mapping"):
        normalize_photontest_trades_from_results(
            [{"strategy_name": "Probe", "trades": [False]}]
        )


@pytest.mark.parametrize("bad_trades", [False, 0, "", {}, b""])
def test_falsey_or_mapping_malformed_trades_container_fails_closed(bad_trades) -> None:
    with pytest.raises(TradeNormalizationError, match="trades container"):
        normalize_photontest_trades_from_results(
            [{"strategy_name": "Probe", "trades": bad_trades}]
        )


@pytest.mark.parametrize("empty_trades", [None, [], (), iter(())])
def test_missing_none_and_empty_iterable_trades_are_valid(empty_trades) -> None:
    normalized = normalize_photontest_trades_from_results(
        [{"strategy_name": "Probe", "trades": empty_trades}]
    )
    assert normalized.empty


def test_empty_results_remain_valid_empty_normalized_frame() -> None:
    normalized = normalize_photontest_trades_from_results([])
    assert normalized.empty
    assert "pnl" in normalized.columns
