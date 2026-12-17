"""A StatsGroup cap the importer drops must be reported, not silently ignored.

`rts_import` must either normalize a supported StatsGroup cap or report it. Silently
discarding a risk control is a fail-open.

The distinction these tests pin is the whole point of the fix: an **unsupported key**
reports. A reporting-only StatsGroup block that declares just `Using` imports quietly.
"""

from __future__ import annotations

import textwrap

import pytest

from photontest.realtest_execution import _stats_groups_from_imported_groups
from photontest.rts_import import (
    _SUPPORTED_STATSGROUP_SETTINGS,
    _convert_stats_groups,
    import_rts,
    parse_rts_text,
)
from photontest.app_services.services.engine_options_schema import ENGINE_OPTIONS_SCHEMA


def _notes_for(script_text: str):
    """Parse, then convert — notes are produced by the converter, not the parser.

    That separation is deliberate: the parser records what the script said, the converter
    decides what to report about it.
    """
    parsed = parse_rts_text(textwrap.dedent(script_text))
    notes: list = []
    _convert_stats_groups(parsed.stats_groups, notes)
    return [
        n
        for n in notes
        if "statsgroup" in str(getattr(n, "key", getattr(n, "path", ""))).lower()
        and getattr(n, "level", "") == "error"
    ]


def test_supported_set_matches_the_normalized_group_contract() -> None:
    assert _SUPPORTED_STATSGROUP_SETTINGS == {
        "using",
        "budget",
        "maxsamesym",
        "maxsamecat",
        "maxpositions",
        "maxnewpos",
        "maxnewpositions",
        "maxinvested",
        "maxlonginv",
        "maxlonginvested",
        "maxshortinv",
        "maxshortinvested",
        "maxlongexp",
        "maxlongexposure",
        "maxshortexp",
        "maxshortexposure",
        "minnetexp",
        "minnetexposure",
        "maxnetexp",
        "maxnetexposure",
        "maxexposure",
        "maxgrossexp",
        "maxgrossexposure",
        "maxnetinv", "minnetinv", "maxnewexp", "maxnewinv",
        "minfreecash", "maxsymexp", "maxcatexp", "maxcatinv",
        # PhotonTest extension: the group exposure cap checked at each entry fill (Rust core)
        "maxfillexp", "maxfillexposure", "fillshrink",
    }


def test_unsupported_cap_is_reported_with_the_key_named() -> None:
    notes = _notes_for(
        """
        StatsGroup: RISK
            Using: A, B
            MaxMysteryExposure: 0.5
        """
    )
    assert notes, "an unhonoured StatsGroup cap must produce a note"
    joined = " ".join(str(getattr(n, "path", "")) + str(getattr(n, "message", "")) for n in notes)
    assert "MaxMysteryExposure" in joined
    assert any(getattr(n, "level", "") == "error" for n in notes)
    assert "NOT imported" in joined


def test_supported_caps_are_normalized_and_reach_executor(tmp_path) -> None:
    path = tmp_path / "supported_caps.rts"
    path.write_text(
        "\n".join(
            [
                "StatsGroup: RISK",
                "    Using: A, B",
                "    MaxPositions: 2",
                "    MaxInvested: 1000",
                "",
                "Strategy: A",
                "    Side: Long",
                "    EntrySetup: True",
                "    ExitRule: False",
                "",
                "Strategy: B",
                "    Side: Long",
                "    EntrySetup: True",
                "    ExitRule: False",
            ]
        ),
        encoding="utf-8",
    )
    cfg, notes = import_rts(str(path))

    assert not [note for note in notes if note.level == "error"]
    assert cfg["groups"][0]["strategies"] == ["A", "B"]
    assert cfg["groups"][0]["max_positions"] == 2.0
    assert cfg["groups"][0]["max_invested"] == 1000.0
    assert cfg["engine_options"]["rt_group_caps"] is True

    runtime_groups = _stats_groups_from_imported_groups(cfg)
    assert runtime_groups["RISK"]["strategies"] == ["A", "B"]
    assert runtime_groups["RISK"]["max_positions"] == 2.0
    assert runtime_groups["RISK"]["max_invested"] == 1000.0


def test_reporting_only_group_raises_no_error_note() -> None:
    """A reporting-only group must import without an error note."""
    assert not _notes_for(
        """
        StatsGroup: LongPair
            Using: LongA, LongB
        """
    )


def test_group_with_only_supported_keys_raises_no_error_note() -> None:
    assert not _notes_for(
        """
        StatsGroup: Mixed
            Using: LongA, ShortA
            MaxSameSym: 2
        """
    )


def test_case_insensitivity_matches_the_rest_of_the_importer() -> None:
    assert not _notes_for(
        """
        StatsGroup: Mixed
            using: A, B
            maxsamesym: 1
        """
    )


def test_nine_group_script_raises_no_error_notes() -> None:
    """A script can mix groups with `MaxSameSym` and reporting-only groups."""
    groups = [
        ("Mixed", "MaxSameSym: 2"),
        ("LongPair", None),
        ("ShortGroup", "MaxSameSym: 1"),
        ("Momentum", None),
        ("MomentumLong", None),
        ("MomentumOnly", "MaxSameSym: 1"),
        ("MomentumShort", None),
        ("longs", None),
        ("shorts", None),
    ]
    body = "".join(
        f"StatsGroup: {name}\n    Using: A, B\n" + (f"    {cap}\n" if cap else "") + "\n"
        for name, cap in groups
    )
    assert not _notes_for(body)


def test_multiple_unsupported_keys_each_reported() -> None:
    notes = _notes_for(
        """
        StatsGroup: RISK
            Using: A
            MaxExposure: 0.5
            MaxMysteryRisk: 1.0
            MaxUnknownPositions: 3
        """
    )
    joined = " ".join(str(getattr(n, "message", "")) for n in notes)
    for key in ("MaxMysteryRisk", "MaxUnknownPositions"):
        assert key in joined, f"{key} not reported"


def test_pre_existing_maxsamesym_info_note_is_unchanged() -> None:
    """Guards the honesty of the assertions above.

    The helper filters to `error`, so "no error note" must not be read as "no notes".
    S-J added error notes; it did not remove the long-standing INFO note that reports a
    group's `MaxSameSym` for allocator mapping.
    """
    parsed = parse_rts_text(
        textwrap.dedent(
            """
            StatsGroup: Mixed
                Using: A, B
                MaxSameSym: 2
            """
        )
    )
    notes: list = []
    _convert_stats_groups(parsed.stats_groups, notes)
    infos = [n for n in notes if getattr(n, "level", "") == "info"]
    assert infos, "the pre-existing MaxSameSym info note must still fire"
    assert any("MaxSameSym" in str(getattr(n, "message", "")) for n in infos)


# --- hardening from the Codex phase review ---------------------------------------


def test_uppercase_supported_keys_are_parsed_not_dropped() -> None:
    """The fail-open the first implementation introduced.

    Extraction read only `Using`/`using` while the supported-key check lowercased every
    spelling, so `USING:` was classified supported, never parsed, and never reported —
    silently losing both the members and the cap.
    """
    parsed = parse_rts_text(
        textwrap.dedent(
            """
            StatsGroup: Mixed
                USING: A, B
                MAXSAMESYM: 3
            """
        )
    )
    assert len(parsed.stats_groups) == 1
    grp = parsed.stats_groups[0]
    assert grp.members == ["A", "B"], "uppercase Using must still yield members"
    assert grp.max_same_symbol == 3, "uppercase MaxSameSym must still yield a cap"
    assert not grp.unsupported


def test_invalid_maxsamesym_is_reported_not_silently_dropped() -> None:
    """A typo previously removed a risk control with no cap and no error."""
    notes = _notes_for(
        """
        StatsGroup: Mixed
            Using: A, B
            MaxSameSym: two
        """
    )
    joined = " ".join(str(getattr(n, "message", "")) for n in notes)
    assert "MaxSameSym" in joined, "an unparseable cap must be reported"


def test_info_note_does_not_give_stale_advice() -> None:
    parsed = parse_rts_text(
        textwrap.dedent(
            """
            StatsGroup: Mixed
                Using: A, B
                MaxSameSym: 2
            """
        )
    )
    notes: list = []
    _convert_stats_groups(parsed.stats_groups, notes)
    infos = [str(getattr(n, "message", "")) for n in notes if getattr(n, "level", "") == "info"]
    assert infos
    assert "if needed" not in " ".join(infos), "stale advice: the executor maps this automatically"


def test_static_parameter_group_caps_retain_combined_gross_symbol_scope(tmp_path) -> None:
    path = tmp_path / "static_group_caps.rts"
    path.write_text(
        textwrap.dedent(
            """
            Parameters:
                slot_limit: 3
                symbol_limit_pct: 15
            StatsGroup: Combined
                MaxSameSym: slot_limit
                MaxSymExp: symbol_limit_pct
            StatsGroup: Risk
                Using: A
                MaxPositions: slot_limit - 1
                MaxLongExp: symbol_limit_pct
            Strategy: A
                Side: Long
                EntrySetup: True
                ExitRule: False
            """
        ),
        encoding="utf-8",
    )

    cfg, notes = import_rts(path)

    assert not [note for note in notes if note.level == "error"]
    combined = next(group for group in cfg["groups"] if group["id"] == "Combined")
    assert combined["strategies"] == ["ALL"]
    assert combined["max_same_symbol"] == 3
    assert combined["max_symbol_exposure"] == 0.15
    risk = next(group for group in cfg["groups"] if group["id"] == "Risk")
    assert risk["max_positions"] == 2.0
    assert risk["max_long_exposure"] == 0.15
    assert "max_symbol_exposure" not in cfg["engine_options"]
    assert cfg["engine_options"]["stats_groups"]["Combined"]["max_symbol_exposure"] == 0.15
    assert cfg["engine_options"]["rt_group_caps"] is True
    assert ENGINE_OPTIONS_SCHEMA["rt_group_caps"].type is bool
    assert ENGINE_OPTIONS_SCHEMA["rt_group_caps"].ui_field is None


def test_unresolved_or_non_integer_static_group_caps_are_errors(tmp_path) -> None:
    path = tmp_path / "bad_static_group_caps.rts"
    path.write_text(
        textwrap.dedent(
            """
            StatsGroup: Risk
                Using: A
                MaxSameSym: 1.5
                MaxPositions: MissingParameter
            Strategy: A
                Side: Long
                EntrySetup: True
                ExitRule: False
            """
        ),
        encoding="utf-8",
    )
    _, notes = import_rts(path)
    errors = [note for note in notes if note.level == "error"]
    assert any("MaxSameSym" in note.path for note in errors)
    assert any("MaxPositions" in note.path for note in errors)


def test_statsgroup_maxsymexp_is_supported() -> None:
    notes = _notes_for(
        """
        StatsGroup: Risk
            Using: A
            MaxSymExp: 15
        """
    )
    assert not notes


@pytest.mark.parametrize("mode", ["Fast", "", "Incremental"])
def test_import_mode_other_than_full_is_an_error(mode: str) -> None:
    parsed = parse_rts_text(
        textwrap.dedent(
            f"""
            Import:
                DataSource: CSV
                ImportMode: {mode}
            Strategy: A
                Side: Long
                EntrySetup: True
                ExitRule: False
            """
        )
    )
    errors = [note for note in parsed.source_notes if note.level == "error"]
    assert any("ImportMode" in note.path for note in errors)


def test_import_mode_full_is_accepted_case_insensitively() -> None:
    parsed = parse_rts_text(
        textwrap.dedent(
            """
            Import:
                DataSource: CSV
                ImportMode: fUlL
            Strategy: A
                Side: Long
                EntrySetup: True
                ExitRule: False
            """
        )
    )
    assert not [note for note in parsed.source_notes if note.level == "error"]
