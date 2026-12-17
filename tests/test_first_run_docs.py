"""The first run stays first: `photontest quickstart` (real prices, the Classic ETF Portfolio) leads every start page.

On 2026-12-14 a README rewrite for new users put the made-up-price tour first and the real-data ETF rotation demo
third, behind a "if your checkout includes it". Nothing failed. These checks make that a test failure.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _section(text: str, heading: str) -> str:
    start = text.index(heading)
    following = re.search(r"^## ", text[start + len(heading):], flags=re.M)
    return text[start:start + len(heading) + (following.start() if following else len(text))]


def _commands(text: str) -> list[str]:
    blocks = re.findall(r"```(?:bash|sh)\n(.*?)```", text, flags=re.S)
    return [line.split("#")[0].strip() for block in blocks for line in block.splitlines() if line.strip()]


def test_readme_quick_start_runs_the_quickstart_right_after_the_install_checks():
    quick = _section((ROOT / "README.md").read_text(encoding="utf-8"), "## Quick start")
    commands = _commands(quick)
    after_install = commands[commands.index("photontest doctor") + 1:]
    assert [c for c in after_install if c != "photontest reference check"][0] == "photontest quickstart"
    assert quick.index("photontest quickstart") < quick.find("research-journey") or "research-journey" not in quick
    assert "Classic ETF Portfolio" in quick and "Past results, not a recommendation" in quick
    assert "docs/assets/quickstart_report.png" in quick


def test_readme_hero_image_shows_the_quickstart_book():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    hero = readme[:readme.index("## Quick start")]
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", hero)
    assert images and images[0] == "docs/assets/photondesk_flagship_book.png"
    assert all((ROOT / image).is_file() for image in re.findall(r"!\[[^\]]*\]\((docs/assets/[^)]+)\)", readme))


def test_quick_start_guide_and_examples_index_lead_with_the_quickstart():
    guide = (ROOT / "docs" / "guides" / "QUICK_START.md").read_text(encoding="utf-8")
    assert _commands(_section(guide, "## 2. Run the quickstart"))[:2] == ["photontest doctor", "photontest quickstart"]
    examples = (ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    table = examples[examples.index("| Example |"):]
    assert "photontest quickstart" in table.splitlines()[2]  # the first row of the examples table
    assert "photontest quickstart" in (ROOT / "SETUP.md").read_text(encoding="utf-8")


def test_the_quickstart_command_and_its_book_ship_with_the_package():
    from photontest import cli
    from photontest.quickstart import SCRIPT

    assert SCRIPT.is_file() and SCRIPT.name == "classic_etf_portfolio.rts"
    assert "photontest.quickstart" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"quickstart"' in Path(cli.__file__).read_text(encoding="utf-8")
