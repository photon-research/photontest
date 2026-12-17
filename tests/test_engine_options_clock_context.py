"""Managed/native validation for source-clock context option metadata."""

import pytest

from photontest.app_services.services.engine_options_schema import sanitize_engine_options
from photontest.engine.options import validate_photon_options


def test_clock_context_options_round_trip_and_label_aliases() -> None:
    clean, warnings, errors = sanitize_engine_options(
        {
            "calendar": "XNYS",
            "timezone": "America/New_York",
            "bar_label": " OPEN ",
        },
        fill_defaults=False,
    )

    assert errors == []
    assert warnings == []
    assert clean == {
        "calendar": "XNYS",
        "timezone": "America/New_York",
        "bar_label": "open",
    }

    runtime = validate_photon_options(clean, strict=True)
    assert runtime["calendar"] == "XNYS"
    assert runtime["timezone"] == "America/New_York"
    assert runtime["bar_label"] == "open"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("start", "start"),
        ("open", "open"),
        ("end", "end"),
        ("close", "close"),
        (" CLOSE ", "close"),
    ],
)
def test_bar_label_aliases_are_normalized_to_lower_case(raw: str, expected: str) -> None:
    clean, _warnings, errors = sanitize_engine_options(
        {"bar_label": raw}, fill_defaults=False
    )
    assert errors == []
    assert clean["bar_label"] == expected

    runtime = validate_photon_options({"bar_label": raw}, strict=True)
    assert runtime["bar_label"] == expected


def test_clock_context_fields_are_absent_when_not_declared() -> None:
    clean, _warnings, errors = sanitize_engine_options({}, fill_defaults=True)
    assert errors == []
    assert all(key not in clean for key in ("calendar", "timezone", "bar_label"))

    no_defaults, _warnings, errors = sanitize_engine_options({}, fill_defaults=False)
    assert errors == []
    assert no_defaults == {}


@pytest.mark.parametrize("key", ["calendar", "timezone", "bar_label"])
@pytest.mark.parametrize("value", [False, 1, 1.5, [], {}])
def test_clock_context_wrong_types_are_field_specific(key: str, value: object) -> None:
    _clean, _warnings, errors = sanitize_engine_options(
        {key: value}, fill_defaults=False
    )
    assert any(key in error and "must be" in error for error in errors), errors

    with pytest.raises((TypeError, ValueError), match=key):
        validate_photon_options({key: value}, strict=True)


@pytest.mark.parametrize("value", ["", "middle", "open-close", "1m"])
def test_invalid_bar_label_is_rejected_with_field_diagnostic(value: str) -> None:
    _clean, _warnings, errors = sanitize_engine_options(
        {"bar_label": value}, fill_defaults=False
    )
    assert any("bar_label" in error for error in errors), errors
    if value:
        assert any("one of" in error for error in errors), errors

    with pytest.raises(ValueError, match="bar_label"):
        validate_photon_options({"bar_label": value}, strict=True)


@pytest.mark.parametrize("key", ["calendar", "timezone"])
def test_empty_clock_context_string_is_rejected(key: str) -> None:
    _clean, _warnings, errors = sanitize_engine_options({key: ""}, fill_defaults=False)
    assert any(key in error and "non-empty" in error for error in errors), errors

    with pytest.raises(ValueError, match=key):
        validate_photon_options({key: ""}, strict=True)
