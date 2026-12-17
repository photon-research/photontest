from pathlib import Path

import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.realtest_source_models import RealTestSourceModel
from photontest.rt_audit import audit_rts_file
from photontest.rts_import import _strip_comments, import_rts, parse_rts_text


def _import(tmp_path: Path, text: str):
    source = tmp_path / "case.rts"
    source.write_text(text, encoding="utf-8")
    return import_rts(source)


@pytest.mark.parametrize("section", ["Strategy: Probe", "Template: Common"])
@pytest.mark.parametrize("second_key", ["Quantity", "quantity", "QUANTITY"])
def test_repeated_ordinary_elements_refuse_before_dict_collapse(tmp_path, section, second_key):
    _, notes = _import(tmp_path, f"{section}\nEntrySetup: 1\nQuantity: 1\n{second_key}: 2\n"
                       + ("Strategy: Probe\nUsing: Common\n" if section.startswith("Template") else ""))
    assert any(n.level == "error" and "Duplicate strategy element" in n.message
               and "Quantity" in n.message for n in notes)


def test_repeated_using_combines_in_authored_order(tmp_path):
    text = """Template: First
Quantity: 2
QtyType: Shares
Template: Second
Quantity: 3
ExitRule: BarsHeld = 1
Strategy: Probe
Using: First
uSiNg: Second
EntrySetup: 1
"""
    script = parse_rts_text(text)
    assert script.strategies[0].fields["Using"] == "First, Second"
    cfg, notes = _import(tmp_path, text)
    assert not [n for n in notes if n.level == "error"]
    assert cfg["strategies"][0]["quantity"] == 2
    assert cfg["strategies"][0]["exit_rule"] == "bars_held == 1"


def test_nested_template_conflicts_use_native_first_parent_precedence(tmp_path):
    cfg, notes = _import(tmp_path, """Template: First
Quantity: 2
Template: Second
Quantity: 3
Template: Nested
Using: First, Second
QtyType: Shares
Strategy: Probe
Using: Nested
EntrySetup: 1
ExitRule: 0
""")
    assert not [n for n in notes if n.level == "error"]
    assert cfg["strategies"][0]["quantity"] == 2


def test_ordered_import_list_occurrences_and_scalar_last_wins(tmp_path):
    text = """Import:
DataSource: CSV
IncludeList: AAA {"first"}
DataPath: one
ExcludeList: CCC
includelist: BBB {"second"}
datapath: two
excludelist: DDD
BarSize: Hourly
barsize: Daily
Strategy: Probe
EntrySetup: 1
ExitRule: 0
"""
    model = parse_rts_text(text).source_model
    assert model.import_list_items == [
        ("IncludeList", 'AAA {"first"}'), ("DataPath", "one"),
        ("ExcludeList", "CCC"), ("includelist", 'BBB {"second"}'),
        ("datapath", "two"), ("excludelist", "DDD"),
    ]
    assert model.import_settings.bar_size == "Daily"
    assert model.import_sources[0]["barsize"] == "Daily"
    assert "BarSize" not in model.import_sources[0]
    assert RealTestSourceModel.from_dict(model.to_dict()).import_list_items == model.import_list_items
    cfg, _ = _import(tmp_path, text)
    roundtrip = PortfolioConfig.from_dict(cfg).to_dict()
    assert RealTestSourceModel.from_dict(roundtrip["realtest_source"]).import_list_items == model.import_list_items


@pytest.mark.parametrize("value", ["1_000", "1.0_0", "1e1_0", ".1_0"])
def test_numeric_underscores_refuse(tmp_path, value):
    _, notes = _import(tmp_path, f"Strategy: Probe\nQtyType: Shares\nQuantity: {value}\nEntrySetup: 1\n")
    assert any(n.level == "error" and "numeric underscores" in n.message for n in notes)


def test_numeric_underscore_scan_preserves_identifiers_and_strings(tmp_path):
    cfg, notes = _import(tmp_path, 'Data:\nScore_100: C\nStrategy: Probe\n'
                        'EntrySetup: "1_000"\nQuantity: Score_100\nExitRule: 0\n')
    assert not [n for n in notes if n.level == "error"]
    assert cfg["strategies"][0]["entry_setup"] == "1"


@pytest.mark.parametrize("name", ['"Probe"', "'Probe'", "1Probe", "Probe-Name"])
def test_invalid_strategy_names_refuse(tmp_path, name):
    _, notes = _import(tmp_path, f"Strategy: {name}\nEntrySetup: 1\nExitRule: 0\n")
    assert any(n.level == "error" and ("Invalid strategy name" in n.message
               or "Spaced strategy names" in n.message) for n in notes)


def test_periods_in_strategy_names_are_preserved(tmp_path):
    cfg, notes = _import(tmp_path, "Strategy: Probe.Name\nEntrySetup: 1\nExitRule: 0\n")
    assert not [n for n in notes if n.level == "error"]
    assert cfg["strategies"][0]["name"] == "Probe.Name"


def test_brace_comments_preserve_meaningful_braces_and_line_positions():
    text = '''EntrySetup: 1 { comment\n and 0 }\nEntryLimit: C {TIF: DAY}
IncludeList: AAA {"members"}
Parameters:\nLookback: 20 {#}
Results:\nProfit: {$0} S.Equity\nPct: {%2} 1\nDate: {//} BarDate
Label: "{comment} // literal"\nNotes: {?}\nMixedFormat: {$0 "Profit"}\n'''
    stripped = _strip_comments(text)
    assert len(stripped) == len(text)
    assert stripped.count("\n") == text.count("\n")
    assert "comment\n" not in stripped
    for meaningful in ('{TIF: DAY}', '{"members"}', '{#}', '{$0}', '{%2}', '{//}', '{?}',
                       '{$0 "Profit"}', '"{comment} // literal"'):
        assert meaningful in stripped


def test_unindented_fields_are_parser_members_in_audit(tmp_path):
    source = tmp_path / "case.rts"
    source.write_text("Settings:\nAccountSize: 100000\nBarSize: Daily\n"
                      "Strategy: Probe\nSide: Long\nEntrySetup: 1\nExitRule: 0\n", encoding="utf-8")
    report = audit_rts_file(source)
    assert not report.has_unsupported


def test_unknown_sections_still_refuse(tmp_path):
    source = tmp_path / "case.rts"
    source.write_text("Strategy: Probe\nEntrySetup: 1\nMysteryBlock: surprise\n", encoding="utf-8")
    report = audit_rts_file(source)
    assert report.has_unsupported
    assert any("MysteryBlock" in f.message for f in report.findings)


@pytest.mark.parametrize("literal,expected", [('"0"', "1"), ('"False"', "1"), ('"hello"', "1"),
                                               ("'True'", "1"), ('""', "0"), ("''", "0")])
def test_whole_quoted_entry_setup_uses_native_truth(tmp_path, literal, expected):
    cfg, notes = _import(tmp_path, f"Strategy: Probe\nEntrySetup: {literal}\nExitRule: 0\n")
    assert not [n for n in notes if n.level == "error"]
    assert cfg["strategies"][0]["entry_setup"] == expected


def test_quoted_truthiness_does_not_change_declarations(tmp_path):
    cfg, notes = _import(tmp_path, 'Strategy: Probe\nEntrySetup: "0"\nExitRule: "0"\nCompounded: "False"\n')
    assert cfg["strategies"][0]["exit_rule"] == "1"
    assert any(n.level == "error" and "Compounded" in n.path for n in notes)
