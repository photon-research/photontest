"""The library's sentences name no option; the command line adds its own."""
from pathlib import Path
import re

from photontest.research import cli_options
from photontest.research.robust import _named, shown

ROOT = Path(cli_options.__file__).parents[1]
FILES = [*(ROOT / "research" / f"{name}.py" for name in ("robust", "signal_report", "tries", "holdout", "trial_registry")),
         ROOT / "app_services/services/data_quality.py"]


def _joined(path: Path) -> str:
    """The file with its split string literals put together."""
    return re.sub(r'(["\'])\s*\n\s*f?\1', "", path.read_text(encoding="utf-8"))


def test_every_sentence_the_command_line_rewrites_is_still_said():
    said = "".join(map(_joined, [*FILES, ROOT / "realtest_execution.py"]))
    assert [text for text in cli_options._SAID if text not in said] == []


def test_no_library_sentence_names_an_option():
    for path in FILES:
        text = _joined(path).split("def script_arguments")[0].split("def main(")[0]
        assert re.findall(r'"[^"\n]*(?:\s--[a-z]|Ctrl\+C)[^"\n]*"', re.sub(r'""".*?"""', "", text, flags=re.S)) == [], path


def test_numbers_that_round_to_nothing_have_no_sign():
    assert [shown(-0.3), shown(-0.001, ".2f"), shown(-0.001, "+.2f"), shown(None)] == ["0", "0.00", "0.00", "n/a"]
    assert [shown(-1234.5, ",.1f"), shown(0.5, "+.2f"), shown(float("-inf"), ".1f")] == ["-1,234.5", "+0.50", "-inf"]


def test_moved_numbers_read_as_in_the_script():
    row = lambda section, key, name, line, value: {"_at": (section, key, "", 0, 0), "name": name, "line": line, "value": value}
    source = "Data:\n    Score: MA(C, 21)\nStrategy: DipBuyer\n    EntrySetup: Score > 0\n"
    moved = [row("data", "score", "data.score@40:20", 40, 21.0), row("data", "score", "data.score@40:33", 40, 63.0),
             row("strategy", "entrysetup", "dipbuyer.entrysetup@6:27", 6, 0.75)]
    assert _named(moved, source) == "Score, line 40: 21, 63 · DipBuyer EntrySetup, line 6: 0.75"
