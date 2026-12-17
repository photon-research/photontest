"""Managed transport validation for additional timeframe source descriptors."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from photontest.app_services.services.engine_options_schema import (
    normalize_tf_data_descriptors,
    sanitize_engine_options,
)


def _descriptor(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "data_source": "flexdata:SPY",
        "start_date": "2024-01-01",
        "end_date": "2024-01-31",
        "options": {
            "timezone": "America/New_York",
            "calendar": "XNYS",
            "session": "rth",
            "bar_label": "close",
            "adjustment_policy": "split_adjusted",
            "flexdata_kwargs": {
                "sync": False,
                "membership": "column",
            },
        },
    }
    value.update(overrides)
    return value


def test_descriptor_timeframe_aliases_and_loader_options_are_normalized() -> None:
    clean, warnings, errors = sanitize_engine_options(
        {"tf_data": {"hourly": _descriptor()}}, fill_defaults=False
    )

    assert errors == []
    assert warnings == []
    assert clean["tf_data"] == {
        "1h": {
            "data_source": "flexdata:SPY",
            "start_date": "2024-01-01",
            "end_date": "2024-01-31",
            "options": {
                "timezone": "America/New_York",
                "calendar": "XNYS",
                "session": "rth",
                "bar_label": "close",
                "adjustment_policy": "split_adjusted",
                "flexdata_kwargs": {
                    "sync": False,
                    "membership": "column",
                },
            },
        }
    }
    json.dumps(clean)


def test_managed_flexdata_sentinel_requires_an_explicit_descriptor() -> None:
    clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": {"daily": "flexdata"}}, fill_defaults=False
    )

    assert clean == {}
    assert any("managed tf_data" in error and "flexdata" in error for error in errors)


def test_duplicate_timeframe_aliases_are_rejected() -> None:
    normalized, errors = normalize_tf_data_descriptors(
        {"daily": _descriptor(), "1d": _descriptor()}
    )

    assert normalized is None
    assert any("duplicate timeframe aliases" in error for error in errors)
    assert any("daily" in error and "1d" in error for error in errors)


@pytest.mark.parametrize(
    ("raw", "field"),
    [
        ({"hourly": []}, "tf_data.hourly"),
        ({"hourly": {"data_source": "", "start_date": "2024-01-01", "end_date": "2024-01-31"}}, "data_source"),
        ({"hourly": {"data_source": "x", "start_date": "2024-1-01", "end_date": "2024-01-31"}}, "start_date"),
        ({"hourly": {"data_source": "x", "start_date": "2024-01-01", "end_date": "2024-01-31", "extra": 1}}, "tf_data.hourly"),
    ],
)
def test_descriptor_shape_errors_identify_the_offending_field(
    raw: dict[str, object], field: str
) -> None:
    _clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": raw}, fill_defaults=False
    )

    assert errors
    assert any(field in error for error in errors), errors


def test_descriptor_date_bounds_are_inclusive_and_ordered() -> None:
    clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": {"1d": _descriptor(start_date="2024-01-31", end_date="2024-01-01")}},
        fill_defaults=False,
    )

    assert clean == {}
    assert any("start_date must be on or before end_date" in error for error in errors)


def test_tf_data_is_absent_from_default_and_no_default_sanitized_options() -> None:
    clean, _warnings, errors = sanitize_engine_options({}, fill_defaults=True)
    assert errors == []
    assert "tf_data" not in clean

    no_defaults, _warnings, errors = sanitize_engine_options({}, fill_defaults=False)
    assert errors == []
    assert "tf_data" not in no_defaults


@pytest.mark.parametrize("option_key", ["tf_data", "shared_cash", "account_type"])
def test_secondary_options_reject_nested_or_account_trading_settings(
    option_key: str,
) -> None:
    descriptor = _descriptor(options={option_key: {} if option_key == "tf_data" else True})
    _clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": {"1d": descriptor}}, fill_defaults=False
    )

    assert any(f"tf_data.1d.options.{option_key}" in error for error in errors), errors


def test_dataframes_are_not_serializable_source_descriptors() -> None:
    _clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": {"1d": pd.DataFrame()}}, fill_defaults=False
    )

    assert any("tf_data.1d" in error and "mapping" in error for error in errors), errors


def test_allowed_loader_option_must_still_be_json_safe() -> None:
    _clean, _warnings, errors = sanitize_engine_options(
        {"tf_data": {"1d": _descriptor(options={"sync": object()})}},
        fill_defaults=False,
    )

    assert any("tf_data.1d.options.sync" in error and "JSON-serializable" in error for error in errors), errors
