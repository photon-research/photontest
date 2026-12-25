"""docs/guides/MARKET_IN_DISGUISE.md: the example runs as printed, finds the mix it was made of and prints what the page shows."""
import re
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "guides" / "MARKET_IN_DISGUISE.md"


def test_the_made_up_disguise_is_found_as_the_page_shows_it(tmp_path, monkeypatch, capsys):
    text = GUIDE.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    page = {}
    for block in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)[:2]:
        exec(block, page)
    shown = re.search(r"^```text\n(.*?)^```", text, re.S | re.M)[1]
    assert capsys.readouterr().out == shown
    found = page["mix"](page["moves"])
    assert found[["SPY", "TLT", "GLD"]].tolist() == pytest.approx([0.5, 0.5, 0.0], abs=0.005)
    assert abs(found["left a year"]) < 2 * found["error"] < 0.005 and found["explained"] > 0.99
    # A strategy with something of its own: 5% a year beside the same mix.
    better = page["mix"](page["moves"].assign(mine=page["moves"]["mine"] + 0.05 / 252))
    assert better["left a year"] - found["left a year"] == pytest.approx(0.05) and better["explained"] == pytest.approx(found["explained"])
