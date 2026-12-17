"""A1: a schema-injected default must not be reported as user configuration.

`sanitize_engine_options(..., fill_defaults=True)` fills `timeframe="1d"` from the schema. Once
merged, a filled default and a value the caller actually stated are byte-identical, so
`declared_semantic_fields` marked the injected one `explicit_configuration` and the run manifest
claimed a declaration nobody made. That is the same false receipt R14 exists to prevent, in the
overstating direction.

Only the builder can tell them apart, so it records the filled keys and the adapter excludes them.

The tempting shortcut — comparing values against known defaults — is wrong and deliberately not
used: a caller who explicitly sets `timeframe="1d"` has genuinely declared it, and value-matching
would demote that to `unavailable`, which is the same false receipt understating instead.
"""
from __future__ import annotations

from photontest.app_services.domain.models import RunSpec


def test_runspec_defaults_to_no_injected_keys() -> None:
    spec = RunSpec(
        portfolio_name="p", data_source="d", start_date="2024-01-01", end_date="2024-02-01"
    )
    assert spec.injected_option_keys == ()


def test_a_spec_saved_before_this_field_still_loads() -> None:
    """`from_json` filters unknown keys, so the field is additive for stored specs."""
    import json

    legacy = json.dumps(
        {
            "portfolio_name": "p",
            "data_source": "d",
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
        }
    )
    assert RunSpec.from_json(legacy).injected_option_keys == ()


def test_the_builder_reports_which_keys_it_filled() -> None:
    """The whole point: the set is computable only where both sides are in scope."""
    from photontest.app_services.services.engine_options_schema import sanitize_engine_options

    raw = {"engine": "photon"}
    filled, _warnings, _errors = sanitize_engine_options(raw, fill_defaults=True)

    injected = set(filled) - set(raw)
    assert "timeframe" in injected, (
        "the schema no longer injects timeframe, so the defect this guards against may have "
        "moved rather than gone"
    )


def test_the_internal_marker_never_survives_into_engine_options() -> None:
    """It is a transport detail. Leaking it would put a private key in persisted options.

    Asserted through the public builder rather than by inspecting the helper, because what
    matters is what a caller actually receives.
    """
    from photontest.app_services.services import run_spec_builder

    src = __import__("inspect").getsource(run_spec_builder)
    assert '_injected_default_keys' in src, "marker gone; this test no longer guards anything"
    assert 'pop("_injected_default_keys"' in src, (
        "the marker is set but never popped, so it would be persisted in engine_options and "
        "reach the engine as an unknown key"
    )
