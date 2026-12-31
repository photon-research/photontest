"""The list of what later versions corrected: each entry names the script it concerns and not its neighbour."""
from pathlib import Path
import re

import pytest

import photontest
from photontest.corrections import CORRECTIONS, LEFT_OUT, of_run, of_script

HEAD = "Settings:\n    DataFile: bars.csv\n"
RULE = "Strategy: S\n    Side: Long\n    Quantity: 10\n    EntrySetup: C > MA(C, 5)\n    ExitRule: C < MA(C, 5)\n"
SIZED = "Strategy: S\n    DynamicSizing: True\n    QtyType: Percent\n"
HOURLY = "Import:\n    DataFile: bars.csv\n    BarSize: %s\nSettings:\n    BarSize: Hourly\n"
NODES = "Node: Trend\n    Slot: CloseToClose\n    Parts: Leaf(\"book:trend\")\nNode: Core\n    Parts: 1.0 * Trend\n%sStrategy: S\n    Weights: Core\n"


@pytest.fixture
def ask(tmp_path):
    def ask(text, made_with="0.10.6", **known):
        (tmp_path / "bars.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n2024-01-02,SPY,1,1,1,1,1\n")
        (tmp_path / "s.rts").write_text(text)
        return [item["said"] for item in of_script(made_with, tmp_path / "s.rts", **known)]
    return ask


@pytest.mark.parametrize("said, concerned, not_concerned, known", [
    ("moment a bar ends", HOURLY % "Hourly\n    BarTimes: Start" + RULE + "    EntrySkip: BarTime > 1000\n", HOURLY % "Hourly" + RULE + "    EntrySkip: BarTime > 1000\n", {"intraday": True}),
    ("on the test's longer bars", HOURLY % "Minute" + RULE, HOURLY % "Hourly" + RULE, {}),
    ("BarsHeld counts", HOURLY % "Hourly" + RULE + "    EntrySkip: BarsHeld > 3\n    BarSize: Daily\n", HOURLY % "Hourly" + RULE + "    EntrySkip: BarsHeld > 3\n", {}),
    ("one symbol a day", HEAD + SIZED + "    Quantity: 50\n", HEAD + SIZED + "    Quantity: 50\n    Symbols: SPY\n", {}),
    ("one symbol a day", HEAD + SIZED + "    Quantity: 50\n", HEAD + SIZED + "    Quantity: 50\n", {"symbols": (2, 1)}),
    ("nearest lot", HEAD + "Template: T\n    ExitLimitQty: Shares / 2\n    ExitLimit: FillPrice * 2\n" + RULE + "    Using: T\n", HEAD + RULE + "    ExitLimit: FillPrice * 2\n", {}),
    ("reached it after the entry", HEAD + RULE + "    EntryLimit: C * 0.99\n    ExitStop: FillPrice * 0.9\n", HEAD + RULE + "    ExitStop: FillPrice * 0.9\n", {}),
    ("not from the price paid", HEAD + RULE + "    ExitStop: FillPrice * 0.9\n", HEAD + RULE + "    ExitStop: C * 0.9\n    Commission: 0.001 * FillPrice\n", {}),
    ("not from the price paid", HEAD + RULE + "    EntryLimit: C * 0.99\n    ExitLimit: FillPrice * 1.1\n", HEAD + RULE + "    EntryTime: ThisClose\n    ExitLimit: FillPrice * 1.1\n", {}),
    ("not from the price paid", HEAD + "Library:\n    Floor: FillPrice * 0.9\n" + RULE + "    ExitStop: Floor\n", HEAD + "Library:\n    Floor: FillPrice * 0.9\n" + RULE + "    ExitStop: C * 0.9\n", {}),
    ("fell a million times", HEAD + RULE + "    EntrySkip: C < BBTop(20, 2)\n    Symbols: SPY, UVXY\n", HEAD + RULE + "    EntrySkip: C < BBTop(20, 2)\n    Symbols: SPY\n", {}),
    ("fell a million times", HEAD.replace("Settings:\n    DataFile: bars.csv", "Import:\n    DataSource: Yahoo\n    IncludeList: SOXS\nSettings:\n    BarSize: Daily") + RULE + "    EntrySkip: C < StdDev(C, 20)\n", HEAD + RULE + "    Symbols: UVXY\n", {}),
    ("without volume", HEAD + RULE + "    EntrySkip: MA(ROC(V, 1), 20) > 5\n", HEAD + RULE + "    EntrySkip: ROC(C, 5) > V\n", {}),
    ("one period late", HEAD + RULE + "    MaxPositions: 3\n    BarSize: Monthly\n    EntryTime: ThisClose\n    ExitTime: ThisClose\n", HEAD + RULE + "    MaxPositions: 3\n    BarSize: Monthly\n", {}),
    ("came later or was halted", HEAD + RULE + "    EntrySkip: SuperTrend(10, 3) > C\n", HEAD + RULE + "    EntrySkip: ATR(10) > 5\n", {}),
    ("MaxSameSym of a group", HEAD + SIZED + "    Quantity: 5\n" + (SIZED + "    Quantity: 5\n").replace("S\n", "T\n", 1) + "StatsGroup: G\n    Using: S, T\n    MaxSameSym: 1\n",
     HEAD + RULE + RULE.replace("S\n", "T\n", 1) + "StatsGroup: G\n    Using: S, T\n    MaxSameSym: 1\n", {}),
    ("A slip formula", HEAD + RULE + "    StopSlip: C * 0.001\n", HEAD + "Parameters:\n    Bp: 0.001\n" + RULE + "    StopSlip: FillPrice * Bp\n", {}),
])
def test_an_entry_names_the_script_it_concerns_and_not_its_neighbour(ask, said, concerned, not_concerned, known):
    both = [{key: value[side] if isinstance(value, tuple) else value for key, value in known.items()} for side in (0, 1)]
    assert [said in line for line in ask(concerned, **both[0])].count(True) == 1 and not any(said in line for line in ask(not_concerned, **both[1]))
    version = next(item.version for item in CORRECTIONS if said in item.said)
    assert not any(said in line for line in ask(concerned, version, **both[0]))
    assert any(said in line for line in ask(concerned, None, **both[0]))  # a run that kept no version is older than the list


@pytest.mark.parametrize("said, strategy, neighbour, options", [
    ("time of day", {"entry_setup": "C > O and Hour < 11"}, {"entry_setup": "C > O"}, {}),
    ("After a purchase at the close", {"entry_time": "this_close", "exit_stop": "entry_price * 0.95"}, {"entry_time": "next_open", "exit_stop": "entry_price * 0.95"}, {}),
    ("After a purchase at the close", {"exit_rule": "C < high_since_entry * 0.9"}, {"exit_rule": "C < 5"}, {"price_on_market": "close"}),
    ("name beside Symbol", {"entry_setup": "Symbol == $SPY"}, {"entry_setup": "Symbol == SPY"}, {}),
    ("UnrealizedPnL in a rule", {"exit_rule": "unrealized_pnl > 100"}, {"exit_rule": "unrealized_pct > 0.1"}, {"point_value": 50.0}),
    ("open_slip_bps", {"position_mode": "target", "quantity_expr": "0.5"}, {"entry_setup": "C > 5"}, {"open_slip_bps": 5.}),
    ("name beside Symbol", {"entry_setup": "InSet(Symbol, \"SPY\")"}, {"entry_setup": "Extern($SPY, C) > 5"}, {}),
])
def test_an_entry_of_python_strategies(said, strategy, neighbour, options):
    ask = lambda fields, **more: [item["said"] for item in of_run("0.10.6", {"strategies": [{"name": "S", **fields}], "engine_options": {**options, **more}}, intraday=True)]
    assert any(said in line for line in ask(strategy)) and not any(said in line for line in ask(neighbour))
    if "time of day" in said:
        assert ask(strategy, timeframe="1h") == []


def test_weight_books(ask, tmp_path):
    (tmp_path / "book.py").write_text("import photontest as pt\n\n\n@pt.column(warmup=2)\ndef trend(data):\n    return data['C'] * 0\n")
    assert ask(HEAD + NODES % "") == [item.said for item in CORRECTIONS if "listed late" in item.said]


@pytest.mark.parametrize("group, options, concerned", [
    ({"max_positions": 5}, {}, True), ({"max_positions": 5}, {"selector_mode": "turns"}, True), ({"MaxInvested": 1.0}, {"selector_mode": "global"}, True),
    ({"max_position": 5}, {"selector_mode": "realtest"}, True), ({"max_positions": 5}, {"selector_mode": "realtest"}, False), ({"max_same_symbol": 1}, {}, False),
    ({"max_positions": 5}, {"position_mode": "target"}, False)])
def test_a_group_limit_of_python_strategies_that_was_not_kept(group, options, concerned):
    mode = {"position_mode": options.pop("position_mode")} if "position_mode" in options else {}
    config = {"strategies": [{"name": "A", **mode}, {"name": "B", **mode}], "engine_options": {**options, "stats_groups": {"G": {"strategies": ["A", "B"], **group}}}}
    assert ["limit of a StatsGroup" in item["said"] for item in of_run("0.11.1", config)] == [True] * concerned
    assert of_run("0.11.2", config) == []


def test_a_script_kept_its_group_limits(ask):
    assert ask(HEAD + RULE + "StatsGroup: G\n    Using: S\n    MaxPositions: 1\n", "0.11.1") == []


@pytest.mark.parametrize("slot, block, said", [
    ("CloseToClose", "DrawdownLadder(steps = [[0.1, 0.5]])", ["added the night and the day up", "a day without a bar"]),
    ("CloseToClose", "VolTarget(0.1, 60)", ["a day without a bar"]), ("Day", "VolTarget(0.1, 60)", ["measured its day from the open", "a day without a bar"]),
    ("CloseToClose", "Block(\"book:kelly\")", []), ("Day", "IntervalCap(day = 1.0)", []), ("CloseToClose", "GrossCap(1.0)", [])])
def test_blocks_that_size_a_weight_book_by_its_own_return(slot, block, said):
    from photontest.corrections import CORRECTIONS, _Run
    from photontest.rts_check import SourceIndex
    from photontest.rts_import import parse_rts_text
    index = SourceIndex(parse_rts_text(HEAD + (NODES % "").replace("CloseToClose", slot).replace("1.0 * Trend\n", f"1.0 * Trend\n    Overlays: {block}\n")))
    run = _Run({"strategies": [{}]}, index)
    found = [item.said for item in CORRECTIONS if item.version == "0.11.2" and item.concerns({}, run)]
    assert len(found) == len(said) and all(words in line for words, line in zip(said, found))


def test_a_line_that_stops_today_is_named_by_the_check(ask):
    line, = ask(HEAD + RULE.replace("Side: Long", "Side Short", 1))
    assert "stops today, line 4" in line and ask(HEAD + RULE.replace("Side: Long", "Side Short", 1), photontest.__version__) == []
    assert ask(HEAD + RULE) == [] == ask("Include: gone.rts\n" + HEAD + RULE)  # a file that is gone is no correction
    (sentence,) = ask(HEAD.replace("bars.csv", "gone.csv") + RULE + "    StopSlip: C * 0.001\n")  # prices that are gone are no line that stops
    assert "A slip formula" in sentence


def test_every_fault_the_changelog_asks_to_check_has_its_entry_or_a_reason():
    text = (Path(photontest.__file__).parents[1] / "CHANGELOG.md").read_text()
    since = text[:text.index("\n## 0.10.6")]
    known = [*(item.changelog for item in CORRECTIONS), *LEFT_OUT]
    assert not [begins for begins in known if begins not in since]
    asked = re.findall(r"^### [^\n]*[Cc]heck your old.*?(?=^###? )", since, re.S | re.M)
    lines = [line for part in asked for line in re.findall(r"^- \*\*(?!You are affected)(.*)", part, re.M)]
    assert len(lines) > 15 and not [line for line in lines if not any(line.startswith(begins) for begins in known)]
