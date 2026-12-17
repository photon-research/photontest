"""R14: the manifest must not present an assumed data semantic as a verified one.

`build_run_input_manifest` is called with `str(opts.get("timezone", "America/New_York"))`
and the same pattern for calendar, session, adjustment and the rest. When the caller
declares nothing -- the common case -- the manifest still records `America/New_York`,
`XNYS`, `rth`, `split_adjusted` as flat strings, indistinguishable from values the user
actually supplied.

So a crypto frame (24/7, no exchange calendar, unadjusted) produces a manifest whose
`content_sha256` is perfectly correct and whose semantic block is confidently wrong. The
digest makes the receipt look authoritative, which is precisely what makes the false
claim dangerous rather than merely untidy.

This is R14 and it must land before R9 (point-in-time wiring) and R10 (two-stage
preview): R10's acceptance is `preview == manifest`, which without R14 would prove only
that two artifacts repeat the same unverified assumption.

The fix records provenance per field rather than trying to *verify* the semantics --
verification needs an exchange calendar and is R9's job. Saying "assumed" is honest and
cheap; saying "America/New_York" when nobody said so is neither.

No schema bump: the field is additive and optional, and `load_input_manifest` recomputes
the digest over the payload as read, so manifests written before this change keep
validating against their own hash. Bumping would reject every existing v2 artifact to buy
nothing.
"""
from __future__ import annotations

import pytest

from photontest.reconciliation_manifest import (
    build_run_input_manifest,
    manifest_sha256,
)

SEMANTIC_FIELDS = (
    "timezone",
    "calendar",
    "session",
    "timeframe",
    "bar_label",
    "adjustment_policy",
)


def _identity() -> dict:
    return {
        "provider": "csv",
        "query_sha256": "a" * 64,
        "content_sha256": "b" * 64,
        "row_count": 100,
        "symbols": ["BTCUSD"],
        "columns": ["O", "H", "L", "C", "V"],
        "coverage": {"first": "2020-01-01", "last": "2020-12-31"},
    }


def _build(**kwargs) -> dict:
    return build_run_input_manifest(
        manifest_id="run-1",
        engine="photon_v3",
        requested_start_date="2020-01-01",
        requested_end_date="2020-12-31",
        loaded_data_identity=_identity(),
        **kwargs,
    )


def test_undeclared_semantics_are_marked_assumed_not_asserted() -> None:
    """The defect in its plainest form: nobody said New York, the manifest says New York."""
    manifest = _build()

    provenance = manifest.get("semantic_field_provenance")
    assert provenance is not None, (
        "manifest records data semantics with no provenance, so an assumed "
        "America/New_York is indistinguishable from a declared one"
    )
    for field in SEMANTIC_FIELDS:
        assert provenance.get(field) == "unavailable", (
            f"{field} was never supplied by the caller but is not marked unavailable"
        )


def test_declared_semantics_are_marked_declared() -> None:
    manifest = _build(timezone="UTC", declared_semantic_fields=("timezone",))

    assert manifest["timezone"] == "UTC"
    assert manifest["semantic_field_provenance"]["timezone"] == "explicit_configuration"
    assert manifest["semantic_field_provenance"]["calendar"] == "unavailable", (
        "declaring one field must not launder the others"
    )


def test_provenance_participates_in_the_digest() -> None:
    """Otherwise the receipt could be edited without breaking its own seal."""
    assumed = _build()
    declared = _build(declared_semantic_fields=tuple(SEMANTIC_FIELDS))

    assert assumed["timezone"] == declared["timezone"], "values must be identical here"
    assert assumed["manifest_sha256"] != declared["manifest_sha256"], (
        "same values, different provenance, same digest -- the provenance is not sealed"
    )
    assert declared["manifest_sha256"] == manifest_sha256(declared)


def test_a_manifest_written_before_this_change_still_validates() -> None:
    """Backward compatibility, checked rather than asserted in a comment.

    `load_input_manifest` recomputes the digest over the payload as read, so a v2 payload
    with no provenance block must still match its own hash. This is the whole reason the
    schema version is not bumped.
    """
    from photontest.reconciliation_manifest import load_input_manifest

    legacy = _build()
    legacy.pop("semantic_field_provenance")
    legacy["manifest_sha256"] = manifest_sha256(legacy)

    import json
    import pathlib
    import tempfile

    path = pathlib.Path(tempfile.mkdtemp()) / "m.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = load_input_manifest(str(path))
    assert "semantic_field_provenance" not in loaded


def test_an_unknown_field_name_is_refused() -> None:
    """A typo'd field name would silently mark a real field assumed forever."""
    with pytest.raises(ValueError, match="not a semantic field"):
        _build(declared_semantic_fields=("timezon",))


def test_the_shared_helper_reads_every_option_key_chain() -> None:
    """All three products build manifests; all three must agree on what "declared" means.

    Each used to fill these fields from its own `options.get(K, DEFAULT)` chain, so a per-caller
    copy of the key map is exactly how they would drift. One roster, one helper.
    """
    from photontest.reconciliation_manifest import (
        SEMANTIC_FIELD_OPTION_KEYS,
        SEMANTIC_MANIFEST_FIELDS,
        declared_semantic_fields,
    )

    assert set(SEMANTIC_FIELD_OPTION_KEYS) == set(SEMANTIC_MANIFEST_FIELDS), (
        "a semantic field with no option keys could never be reported as declared"
    )

    assert declared_semantic_fields({}) == ()
    assert declared_semantic_fields({"timezone": "UTC"}) == ("timezone",)
    # Fallback chains: either key counts.
    assert "session" in declared_semantic_fields({"flexdata_session": "eth"})
    assert "timeframe" in declared_semantic_fields({"flexdata_timeframe": "5m"})
    # An explicit None is absence, not a declaration.
    assert declared_semantic_fields({"calendar": None}) == ()


def test_a_field_derived_from_the_data_is_a_loader_fact() -> None:
    """The protocol engine takes `timeframe` from the loaded frame's temporal contract.

    That is a fact about the data. Calling it configuration would overstate what the user said;
    calling it unavailable would understate what the run knew. It gets its own state.
    """
    manifest = _build(loader_fact_fields=("timeframe",))

    provenance = manifest["semantic_field_provenance"]
    assert provenance["timeframe"] == "loader_fact"
    assert provenance["calendar"] == "unavailable"


def test_every_emitted_state_is_one_the_spec_defines() -> None:
    from photontest.reconciliation_manifest import SEMANTIC_PROVENANCE_STATES

    emitted = set(_build(
        declared_semantic_fields=("timezone",), loader_fact_fields=("timeframe",)
    )["semantic_field_provenance"].values())

    assert emitted <= set(SEMANTIC_PROVENANCE_STATES)
    assert emitted == {"loader_fact", "explicit_configuration", "unavailable"}


def test_an_unknown_field_name_is_refused_for_loader_facts_too() -> None:
    import pytest as _pytest

    with _pytest.raises(ValueError, match="not a semantic field"):
        _build(loader_fact_fields=("timefrmae",))


def test_a_nested_flexdata_session_is_a_declaration_with_a_value() -> None:
    """S6 / Bug 32: `flexdata_kwargs["session"]` is the channel the loader actually consumes,
    and the manifest previously could not see it — a run could load Globex bars while its
    receipt confidently said `rth`, assumed. One resolver now feeds both the declared-fields
    set and the recorded value, so they cannot disagree."""
    from photontest.reconciliation_manifest import (
        declared_semantic_fields,
        resolve_session_option,
    )

    opts = {"flexdata_kwargs": {"session": "globex"}}
    assert resolve_session_option(opts) == "globex"
    assert "session" in declared_semantic_fields(opts)

    assert resolve_session_option({}) is None
    assert "session" not in declared_semantic_fields({})

    # Conflicting spellings are refused, never ranked: the loader consumes only the nested
    # channel, so ranking the top-level one would let the load and the record disagree.
    both = {"session": "rth", "flexdata_kwargs": {"session": "globex"}}
    with pytest.raises(ValueError, match="conflicting session"):
        resolve_session_option(both)

    # Agreeing spellings are fine — one value, however spelled.
    agreeing = {"session": "rth", "flexdata_kwargs": {"session": "rth"}}
    assert resolve_session_option(agreeing) == "rth"


def test_direct_engine_path_does_not_launder_resolved_values_into_declarations() -> None:
    """Audit F-03: on direct `run_backtest`, provenance was computed AFTER
    `resolve_timeframe_options` merged frame attributes and `validate_photon_options` filled
    defaults, so an injected or frame-derived timeframe read as explicit_configuration. The
    declared set must come from the raw caller options only.
    """
    import numpy as np
    import pandas as pd
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine.run import run_backtest

    rows = []
    for i in range(30):
        c = 100.0 + np.sin(i / 3.0) + i * 0.1
        rows.append(
            (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
             c - 0.5, c + 1.0, c - 1.0, c, 1_000.0)
        )
    frame = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5,
    )

    def _manifest(options: dict) -> dict:
        result = run_backtest([strategy], frame, initial_capital=100_000.0, options=options)
        if isinstance(result, list):
            result = result[0]
        return dict(result.get("input_manifest") or {})

    silent_manifest = _manifest({})
    assert silent_manifest.get("timezone") is None
    assert silent_manifest.get("calendar") is None
    silent = dict(silent_manifest.get("semantic_field_provenance") or {})
    assert silent.get("timezone") != "explicit_configuration", (
        "an unset timezone was laundered into explicit_configuration by "
        "resolution/validation filling it before provenance was read"
    )
    assert silent.get("calendar") != "explicit_configuration"
    assert silent.get("timeframe") != "explicit_configuration"

    declared_manifest = _manifest(
        {"timezone": "UTC", "calendar": "24/7", "timeframe": "1d"}
    )
    assert declared_manifest["timezone"] == "UTC"
    assert declared_manifest["calendar"] == "24/7"
    declared = dict(declared_manifest["semantic_field_provenance"])
    assert declared.get("timezone") == "explicit_configuration"
    assert declared.get("calendar") == "explicit_configuration"
    assert declared.get("timeframe") == "explicit_configuration", (
        "a timeframe the caller DID state must remain a declaration"
    )
