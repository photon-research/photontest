"""Every ```rts example in docs/RTS_LANGUAGE.md and every script in examples/rts/ checks clean.

A block or script may carry one marker comment:

- ``// expect-error: TEXT``: the check must refuse it with an error containing TEXT.

The check is ``photontest -check`` (``check_rts``). Scripts without a data source use a tiny
synthetic hourly CSV as their default data, as ``--data`` would give it (at the script's own minute size when its
Settings say ``BarSize: N-Minute``). The ``datasets_*`` examples need flexdata for the catalog names.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.rts_check import check_rts
from tools.rts_scoreboard import default_timeframe

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "RTS_LANGUAGE.md"
EXAMPLES = ROOT / "examples" / "rts"

_MARKER = re.compile(r"//\s*(expect-error):\s*(.+?)\s*$", re.M)


def _guide_blocks() -> list[tuple[str, str]]:
    text = GUIDE.read_text(encoding="utf-8")
    blocks = []
    for match in re.finditer(r"^```rts\n(.*?)^```", text, re.M | re.S):
        line = text.count("\n", 0, match.start()) + 1
        blocks.append((f"guide-L{line}", match.group(1)))
    return blocks


def _example_scripts() -> list[tuple[str, str]]:
    return [(path.name, path.read_text(encoding="utf-8")) for path in sorted(EXAMPLES.glob("*.rts"))]


@pytest.fixture(scope="module")
def bars_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("rts_language")
    index = pd.date_range("2024-11-01", "2025-02-28 23:00", freq="h")
    rng = np.random.default_rng(7)
    frames = []
    for i, symbol in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]):
        close = 100 * (i + 1) * np.exp(np.cumsum(rng.normal(0.0001, 0.008, len(index))))
        open_ = np.r_[close[0], close[:-1]]
        frames.append(pd.DataFrame({
            "Date": index.strftime("%Y-%m-%d"), "Time": index.strftime("%H:%M"), "Symbol": symbol,
            "Open": open_.round(4), "High": (np.maximum(open_, close) * 1.002).round(4),
            "Low": (np.minimum(open_, close) * 0.998).round(4), "Close": close.round(4), "Volume": 1000.0,
            "funding_rate": np.where(index.hour % 8 == 0, 0.0001, 0.0),
        }))
    pd.concat(frames).to_csv(folder / "bars.csv", index=False)
    return folder


def _check_errors(text: str, folder: Path, name: str) -> list[str]:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    # Only the schema is read: a script on minute bars (Settings BarSize: 10-Minute) gets the same file at its size.
    default = {"kind": "csv", "path": str(folder / "bars.csv"), "timeframe": default_timeframe(text)}
    return [f"{d.code}: {d.message}" for d in check_rts(path, data=default) if d.severity == "error"]


def _assert_checks(case: str, text: str, folder: Path) -> None:
    errors = _check_errors(text, folder, re.sub(r"\W", "_", case) + ".rts")
    marker = _MARKER.search(text)
    if marker is None:
        assert not errors, f"{case} should check clean:\n" + "\n".join(errors)
        return
    expected = marker.group(2)
    assert any(expected.casefold() in error.casefold() for error in errors), (
        f"{case} should be refused with {expected!r}, got:\n" + "\n".join(errors or ["no error"]))


def test_guide_has_examples() -> None:
    assert len(_guide_blocks()) >= 15


@pytest.mark.parametrize(("case", "text"), _guide_blocks(), ids=[case for case, _ in _guide_blocks()])
def test_guide_example_checks(case: str, text: str, bars_dir: Path) -> None:
    _assert_checks(case, text, bars_dir)


def test_examples_folder_has_ten_commented_scripts() -> None:
    scripts = _example_scripts()
    assert len(scripts) == 10
    for name, text in scripts:
        assert text.startswith("//"), f"{name} must start with a plain-words comment"


@pytest.mark.parametrize(("case", "text"), _example_scripts(), ids=[case for case, _ in _example_scripts()])
def test_example_script_checks(case: str, text: str, bars_dir: Path) -> None:
    if case.startswith("datasets_"):
        pytest.importorskip("photondata", reason="dataset examples check their names against the FlexData catalog")
    _assert_checks(case, text, bars_dir)
