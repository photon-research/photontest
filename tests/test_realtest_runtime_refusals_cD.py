from pathlib import Path

import pytest

from photontest.config_schema import ConfigError
from photontest.loader import load
from photontest.normalize import normalize_expression
from photontest.rt_audit import audit_rts_file
from photontest.rts_import import import_rts


def _script(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "native_parse_refusal.rts"
    path.write_text(source, encoding="utf-8")
    return path


@pytest.mark.parametrize("identifier", ["DaysHeld", "S.NumPos", "daysheld", "s.numpos"])
@pytest.mark.parametrize("field", ["EntrySetup", "ExitRule", "Quantity", "EntryTradeValue", "DebugExit"])
def test_native_parse_failures_refused_in_strategy_fields(tmp_path, identifier, field):
    setup = "" if field == "EntrySetup" else "    EntrySetup: 1\n"
    source = f"Strategy: Main\n{setup}    {field}: {identifier} > 1\n"
    path = _script(tmp_path, source)
    _, notes = import_rts(path)
    refusals = [note for note in notes if "native parse error" in note.message]
    assert len(refusals) == 1
    assert refusals[0].level == "error"
    assert refusals[0].path == f"Main.{field}"
    assert identifier.casefold() in refusals[0].message.casefold()
    assert "2.0.99.22" in refusals[0].message
    with pytest.raises(ConfigError, match="native parse error"):
        load(path)


@pytest.mark.parametrize("identifier", ["DaysHeld", "S.NumPos"])
@pytest.mark.parametrize("source, expected_path", [
    ("Data:\n    Gate: {id}\nLibrary:\n    Alias: Gate\nStrategy: Main\n    EntrySetup: Alias\n", "_portfolio.data.Gate"),
    ("Library:\n    Gate: {id}\nStrategy: Main\n    EntrySetup: Gate\n", "_portfolio.library.Gate"),
    ("Template: Base\n    ExitRule: {id}\nTemplate: Derived\n    Using: Base\nStrategy: Main\n    Using: Derived\n    EntrySetup: 1\n", "Main.ExitRule"),
    ("StatsGroup: Book\n    Using: Main\n    MaxEntries: {id}\nStrategy: Main\n    EntrySetup: 1\n", "Book.MaxEntries"),
    ("Combined:\n    MaxExposure: {id}\nStrategy: Main\n    EntrySetup: 1\n", "Combined.max_gross_exposure"),
    ("TestData:\n    Gate: {id}\nStrategy: Main\n    EntrySetup: 1\n", "_portfolio.test_data.Gate"),
    *[(f"{section}:\n    Obs: {{id}}\nStrategy: Main\n    EntrySetup: 1\n", f"_portfolio.{section}.Obs")
      for section in ("Results", "Trades", "Graphs", "TestScan")],
    ("Scan:\n    Obs: {id}\nStrategy: Main\n    EntrySetup: 1\n", "_portfolio.Scan.Obs"),
])
def test_native_parse_failures_refused_across_source_formulas(tmp_path, identifier, source, expected_path):
    _, notes = import_rts(_script(tmp_path, source.format(id=identifier)))
    refusals = [note for note in notes if "native parse error" in note.message]
    assert len(refusals) == 1
    assert refusals[0].level == "error"
    assert refusals[0].path == expected_path


@pytest.mark.parametrize("identifier", ["DaysHeld", "S.NumPos"])
def test_parameters_value_that_is_not_numeric_is_refused(tmp_path, identifier):
    # A Parameters value must be a numeric list or a step/mult loop; the import refuses anything else (P1-8).
    with pytest.raises(ValueError, match="Parameters requires a numeric list"):
        import_rts(_script(tmp_path, f"Parameters:\n    Gate: {identifier}\nStrategy: Main\n    EntrySetup: Gate\n"))


@pytest.mark.parametrize("expression", [
    'External("DaysHeld") > 0',
    'External("S.NumPos") > 0',
    "Extern($DaysHeld, C) > 0",
    "Extern(@DaysHeld, C) > 0",
    "Extern($S.NumPos, C) > 0",
    "Extern(@S.NumPos, C) > 0",
    "MyDaysHeld > 0",
    "DaysHeldValue > 0",
    "S.NumPositions > 0",
    "1 /* DaysHeld and S.NumPos */",
    "1 // DaysHeld and S.NumPos",
])
def test_native_refusals_ignore_literals_comments_and_longer_names(tmp_path, expression):
    path = _script(tmp_path, f"Strategy: Main\n    EntrySetup: {expression}\n")
    _, notes = import_rts(path)
    assert not [note for note in notes if "native parse error" in note.message]
    report = audit_rts_file(path)
    assert not [finding for finding in report.findings if finding.construct == "DaysHeld"]


@pytest.mark.parametrize("identifier", ["DaysHeld", "S.NumPos"])
def test_audit_reports_native_parse_refusal(tmp_path, identifier):
    report = audit_rts_file(_script(tmp_path, f"Strategy: Main\n    EntrySetup: 1\n    ExitRule: {identifier} > 1\n"))
    assert report.has_unsupported
    assert any(finding.compatibility_class == "unsupported" and "native parse error" in finding.message
               and identifier in finding.evidence for finding in report.findings)
    assert not any(finding.compatibility_class == "recipe-required" and "DaysHeld" in finding.construct
                   for finding in report.findings)


def test_native_refusals_are_import_scoped():
    assert normalize_expression("DaysHeld > 2", source="photon") == "DaysHeld > 2"
    assert normalize_expression("S.NumPos > 2", source="photon") == "S.NumPos > 2"


def test_native_refusals_ignore_source_names_and_notes(tmp_path):
    path = _script(tmp_path, "Template: DaysHeld\n    ExitRule: BarsHeld > 1\n"
                   "Strategy: S.NumPos\n    Using: DaysHeld\n    Notes: DaysHeld and S.NumPos\n    EntrySetup: 1\n")
    _, notes = import_rts(path)
    assert not [note for note in notes if "native parse error" in note.message]


def test_native_refusals_find_wrapped_and_offset_statistics(tmp_path):
    path = _script(tmp_path, "Strategy: Main\n    EntrySetup: 1\n"
                   "    ExitRule: DaysHeld > Combined(S.NumPos[1]) or Extern(@Other, S.NumPos)\n")
    _, notes = import_rts(path)
    refusals = [note for note in notes if "native parse error" in note.message]
    assert len(refusals) == 2
    assert all(note.level == "error" and note.path == "Main.ExitRule" for note in refusals)
