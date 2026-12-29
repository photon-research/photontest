from pathlib import Path

import pytest

from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.realtest_source_models import RealTestSourceModel
from photontest.rt_audit import audit_rts_file
from photontest.realtest_execution import run_rts
from photontest.rts_check import RtsRefusal, check_rts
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
    assert any(n.level == "error" and "only one can count" in n.message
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


_HEAD = "Settings:\n    DataFile: bars.csv\n    BarSize: Daily\n    AccountSize: 100000\n"  # lines 1 to 4
_RULES = "    EntrySetup: C > O\n    ExitRule: BarsHeld >= 1\n"


def _refusals(tmp_path, text, name="case.rts"):
    """``[(file, line, message)]`` of the errors ``-check`` prints; the run and its check share them."""
    (tmp_path / "bars.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n" + "".join(
        f"2024-01-0{day},{symbol},10,12,9,11,100\n" for day in (2, 3, 4, 5) for symbol in ("AAA", "BBB")))
    source = tmp_path / name
    source.write_text(text, encoding="utf-8")
    return [(Path(row.file).name, row.line, row.message) for row in check_rts(source) if row.severity == "error"]


@pytest.mark.parametrize("block, line, dropped", [
    ("Strategy: A\n    Side Short\n" + _RULES, 6, "'Side Short'"),
    (f"Strategy: A\n{_RULES}StatsGroup: G\n    MaxPositions 1\n    Using: A\n", 9, "'MaxPositions 1'"),
    (f"Settings:\n    // a comment line is no item\n\n    StartDate 2024-01-03\nStrategy: A\n{_RULES}", 8, "'StartDate 2024-01-03'"),
    (f"Parameters:\n    N 5\nStrategy: A\n{_RULES}", 6, "'N 5'"),
])
def test_a_first_line_without_its_colon_stops_at_its_line(tmp_path, block, line, dropped):
    ((_, found, message),) = _refusals(tmp_path, _HEAD + block)
    assert found == line and f"{dropped} on line {line} " in message
    with pytest.raises(RtsRefusal, match=dropped) as run:
        run_rts(tmp_path / "case.rts")
    assert run.value.line == line


def test_an_uncounted_line_of_an_include_is_named_in_its_own_file(tmp_path):
    (tmp_path / "sleeve.rts").write_text(f"Strategy: A\n{_RULES}Strategy: B\n    Side Short\n{_RULES}")
    ((file, line, message),) = _refusals(tmp_path, _HEAD + "Include: sleeve.rts\n")
    assert (file, line) == ("sleeve.rts", 5) and "sleeve.rts" in message


def test_free_text_in_notes_and_comments_is_no_mistake(tmp_path):
    assert not _refusals(tmp_path, f"{_HEAD}Notes:\n    Side Short\n    N: 1\n    N: 2\nStrategy: A\n    // Side Short\n{_RULES}")


@pytest.mark.parametrize("word", ["Notes", "TradeList", "Pyramiding"])
def test_a_note_below_a_strategy_does_not_cut_it_off(tmp_path, word):
    rules = "    EntrySetup: C > O\n"
    rest = "    ExitRule: BarsHeld >= 1\n    Quantity: 10\n"
    _, line, message = _refusals(tmp_path, f"{_HEAD}Strategy: A\n{rules}    {word}:\n        buys strength\n{rest}")[0]
    assert line == 7 and f"starts a new section inside 'Strategy: A'" in message and "on one line, or after //" in message
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n{rules}{rest}Notes:\n    buys strength\n")  # a section of its own
    assert not _refusals(tmp_path, f"Settings:\n    DataFile: bars.csv\n  Parameters:\n    N: 1\nStrategy: A\n{rules}{rest}")  # any indent


@pytest.mark.parametrize("mark, close", [("{", "}"), ("/*", "*/")])
def test_a_comment_that_is_never_closed_stops_at_its_line(tmp_path, mark, close):
    rules = "    EntrySetup: C > O\n    {} leave after a day\n    ExitRule: BarsHeld >= 1\n"
    ((_, _line, message),) = _refusals(tmp_path, f"{_HEAD}Strategy: A\n" + rules.replace("{}", mark))
    assert "The comment that starts on line 7 of" in message and "is never closed" in message
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n" + rules.replace("{}", mark).replace("a day", f"a day {close}"))
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n{_RULES}Notes:\n    free text {mark} open\n")
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n{_RULES}    // a line {mark} open\n")


def test_a_group_with_a_limit_and_no_strategies_is_refused(tmp_path):
    head = f"{_HEAD}Strategy: A\n{_RULES}Strategy: B\n{_RULES}"
    ((_, _line, message),) = _refusals(tmp_path, head + "StatsGroup: G\n    MaxPositions: 1\n")
    assert "StatsGroup 'G' has limits but no Using" in message and "write Combined:" in message
    for group in ("StatsGroup: G\n    MaxPositions: 1\n    Using: A, B\n", "Combined:\n    MaxPositions: 1\n", "StatsGroup: G\n"):
        assert not _refusals(tmp_path, head + group), group


@pytest.mark.parametrize("group", ["StatsGroup: G", "Combined:"])
def test_a_repeated_group_limit_stops_and_repeated_using_lines_join(tmp_path, group):
    head = f"{_HEAD}Strategy: A\n{_RULES}Strategy: B\n{_RULES}{group}\n"
    for first, second in (("MaxPositions", "maxpositions"), ("MaxExposure", "MaxGrossExp")):  # two names of one limit
        ((_, line, message),) = _refusals(tmp_path, head + f"    {first}: 100\n    {second}: 200\n    Using: A, B\n")
        assert line == 13 and f"'{second}' on line 13 repeats '{first}' on line 12 in the same {group.rstrip(':')}" in message
    joined = parse_rts_text(head + "    Using: A\n    MaxPositions: 1\n    using: B\n").stats_groups[0]
    assert joined.members == ["A", "B"] and joined.caps == {"max_positions": 1.0}


def test_which_names_may_repeat_in_a_block(tmp_path):
    rules = f"Strategy: A\n{_RULES}"
    # RealTest keeps the last of a restated setting and of a repeated parameter.
    assert not _refusals(tmp_path, f"{_HEAD}    AccountSize: 5000\nParameters:\n    N: 1\n    N: 2\n{rules}")
    # A name of the script's own may be defined again only with AllowSameName.
    twice = "Results:\n    Net: S.NetPct\n    Net: S.Equity\n"
    ((_, line, message),) = _refusals(tmp_path, _HEAD + rules + twice)
    assert line == 10 and "'Net'" in message
    assert not _refusals(tmp_path, f"{_HEAD}    AllowSameName: True\n{rules}{twice}")


@pytest.mark.parametrize("group, again", [("Combined:", "combined:"), ("StatsGroup: G", "StatsGroup: g"),
                                          ("Combined:", "StatsGroup: Combined")])
def test_a_second_group_of_one_name_stops_and_names_both(tmp_path, group, again):
    rules = f"Strategy: A\n{_RULES}"
    (tmp_path / "more.rts").write_text(f"{again}\n    Using: A\n    MaxSameSym: 1\n")
    first = f"{_HEAD}{rules}{group}\n    Using: A\n    MaxPositions: 1\n"
    ((_, line, message),) = _refusals(tmp_path, first + f"{again}\n    Using: A\n    MaxSameSym: 1\n")
    assert line == 11 and "on line 11 repeats" in message and "on line 8" in message
    ((file, line, message),) = _refusals(tmp_path, first + "Include: more.rts\n")
    assert (file, line) == ("more.rts", 1) and "line 1 of more.rts repeats" in message


@pytest.mark.parametrize("banner", ["{***** 5 *****}", "{//}", "-----", "=== rules ==="])
def test_a_banner_under_a_header_is_no_lost_line(tmp_path, banner):
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n    {banner}\n{_RULES}")


@pytest.mark.parametrize("text, line, named", [
    (f"Settings{_HEAD[9:]}Strategy: A\n{_RULES}", 1, "'Settings'"),  # as the first line of the file too
    (f"{_HEAD}Strategy A\n{_RULES}", 5, "'Strategy A'"),
    (f"{_HEAD}Strategy: A\n{_RULES}    Strategy B-2\n{_RULES}", 8, "'Strategy B-2'"),  # indented, below a formula
    (f"{_HEAD}Strategy: A\n{_RULES}Combined\n    MaxPositions: 1\n", 8, "'Combined'"),
    (f"{_HEAD}Strategy: A\n{_RULES}Combined: MaxPositions: 1\n", 8, "'MaxPositions: 1'"),
    (f"{_HEAD}Settings: AccountSize: 5000\nStrategy: A\n{_RULES}", 5, "'AccountSize: 5000'"),
])
def test_a_header_without_its_colon_or_with_text_it_does_not_read_stops(tmp_path, text, line, named):
    assert any(row[1] == line and named in row[2] and f"line {line} " in row[2] for row in _refusals(tmp_path, text))


def test_a_formula_line_at_the_left_edge_is_no_header(tmp_path):
    assert not _refusals(tmp_path, f"{_HEAD}Library:\nBoth: C > O and\nCombined(S.Equity) > 0\nStrategy: A\n{_RULES}")


@pytest.mark.parametrize("name", ["Quantity", "QtyType", "Side", "MaxPositions", "MaxSetups", "AllowNoVolume"])
def test_a_blank_item_does_not_hide_the_value_of_its_template(tmp_path, name):
    template = f"{_HEAD}Template: Base\n    QtyType: Percent\n    Quantity: 10\nStrategy: A\n    Using: Base\n    {name}:"
    ((_, line, message),) = _refusals(tmp_path, f"{template}\n{_RULES}")
    assert line == 10 and f"'{name}' on line 10 has no value" in message


def test_a_value_on_the_next_line_is_no_blank(tmp_path):
    assert not _refusals(tmp_path, f"{_HEAD}Strategy: A\n{_RULES}    Quantity:\n        10\n")


@pytest.mark.parametrize("block", ["Results:\n    Using: S.NetPct\n    Using: S.Equity\n",
                                   "Parameters:\n    N: 3\nOffsets:\n    Rebalance: None\n    Rebalance: Continuous\n    m00: N = 3\n"])
def test_a_repeat_stops_in_every_block_that_keeps_one(tmp_path, block):
    assert any("only one can count" in message for _, _, message in _refusals(tmp_path, f"{_HEAD}Strategy: A\n{_RULES}{block}"))
