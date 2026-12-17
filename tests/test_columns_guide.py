"""The columns guide (docs/guides/COLUMNS_AND_LEARN.md) against its example files in examples/columns/.

A block marked ``<!-- file: path -->`` shows that file. The example scripts pass ``-check`` without importing their
column code, and make the same trades on both cores. Their Learn items use ridge or logistic, so they run without
LightGBM, and their forecast reports are the same on both cores. The demo data is written to a temporary folder.
"""
from __future__ import annotations

import re
import runpy
import sys
from pathlib import Path

import pytest

import photontest as pt
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guides" / "COLUMNS_AND_LEARN.md"
EXAMPLES = ROOT / "examples" / "columns"
BLOCK = re.compile(r"(?:<!-- file: (\S+) -->\n)?```(\w+)\n(.*?)^```", re.S | re.M)
BLOCKS = BLOCK.findall(GUIDE.read_text(encoding="utf-8"))  # (file marker or "", language, body)
SCRIPTS = sorted(EXAMPLES.glob("*.rts"))
COLUMN_MODULES = ("demo_columns", "demo_columns.features", "demo_columns_rs", "demo_columns_rs._native")


@pytest.fixture
def demo_data(tmp_path, monkeypatch):
    """Runs make_demo_data.py in tmp_path (which becomes the working folder) and binds the scripts' DataFile to it."""
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "demo_columns.features,demo_columns_rs")
    monkeypatch.syspath_prepend(str(EXAMPLES / "demo_columns"))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES / "make_demo_data.py"))
    return {"columns_demo.csv": str(tmp_path / "columns_demo.csv")}


def test_guide_plain_text():
    text = GUIDE.read_text(encoding="utf-8")
    assert "—" not in text  # no em dashes
    assert len(re.findall(r"^```", text, re.M)) == 2 * len(BLOCKS)  # every fence is in a parsed block
    assert {language for _, language, _ in BLOCKS} <= {"rts", "python", "toml", "bash", "text"}
    assert all(marker for marker, language, _ in BLOCKS if language == "rts")


def _learn_calls(text: str) -> list[str]:
    """The text of every ``Learn(...)`` call, up to its closing bracket."""
    calls = []
    for match in re.finditer(r"Learn\(", text):
        depth, end = 0, match.start()
        for end in range(match.end() - 1, len(text)):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            if depth == 0:
                break
        calls.append(text[match.start():end + 1])
    return calls


def test_learn_examples_need_no_lightgbm():
    """Every Learn item the guide runs or shows as a file names a NumPy model, or searches a budget's ladder without
    a model (a ladder learner that is not installed is left out), so it runs on a bare install."""
    calls = [call for _, language, body in BLOCKS if language in ("rts", "python") for call in _learn_calls(body)]
    calls += [call for path in SCRIPTS for call in _learn_calls(path.read_text(encoding="utf-8"))]
    assert calls
    assert all(re.search(r"model\s*=\s*[\"']?(ridge|logistic)\b", call)
               or (re.search(r"budget\s*=\s*normal\b", call) and "model" not in call) for call in calls), calls


def test_file_blocks_match():
    shown = set()
    for marker, language, body in BLOCKS:
        if not marker:
            continue
        source = (ROOT / marker).read_text(encoding="utf-8")
        if language == "rts":
            assert body.removesuffix("\n") == source.removesuffix("\n"), marker
        else:
            assert body in source, marker
        shown.add(marker)
    assert {path.relative_to(ROOT).as_posix() for path in SCRIPTS} <= shown


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_examples_check_clean(script, demo_data, monkeypatch):
    for name in COLUMN_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert [str(item) for item in check_rts(script, file_bindings=demo_data) if item.severity == "error"] == []
    assert not set(COLUMN_MODULES) & set(sys.modules)  # -check never imports column code


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_examples_run_on_both_cores(script, demo_data):
    pytest.importorskip("photon_rust_core")
    if "demo_columns_rs:" in script.read_text(encoding="utf-8"):
        pytest.importorskip("demo_columns_rs")  # built and installed only by hand (guide section 7)
    python, rust = (run_rts(script, file_bindings=demo_data, engine_options={"core": core})
                    for core in ("python", "rust_only"))
    assert rust.core_path == "rust", rust.core_fallback
    assert len(python.results[0]["trades"]) == len(rust.results[0]["trades"]) > 0
    assert rust.results[0]["final_equity"] == pytest.approx(python.results[0]["final_equity"], rel=1e-6)
    if "Learn(" in script.read_text(encoding="utf-8"):
        report = python.results[0]["learn"]
        assert report == rust.results[0]["learn"]
        # A trade target's sparse trades seldom give 5 on a date for the rank correlation: its take or skip table
        # is scored instead (META_PLAN M4).
        assert all(item["fits"] > 0 and (item["skill"]["dates"] > 0 or (
            item.get("primary") and item["filter"]["coverage"]["scored"] > 0)) for item in report["items"]), report


API = [body for marker, language, body in BLOCKS if language == "python" and not marker]  # Column, then Learn


def test_python_api_block(demo_data):
    pytest.importorskip("photon_rust_core")
    api = API
    if not api:
        pytest.skip("the guide has no Python API block")
    namespace: dict = {}
    exec(api[0], namespace)  # reads columns_demo.csv from the working folder
    rust = pt.run_backtest_advanced_fast(namespace["strategy"], namespace["data"],
                                         options={"feature_providers": [namespace["mom_z"]], "core": "rust_only"})
    assert rust["core_path"] == "rust"
    assert len(rust["trades"]) == len(namespace["result"]["trades"]) > 0


def test_python_learn_block(demo_data, capsys):
    """The Learn block continues the Column block: it reads its ``data`` and ``mom_z``."""
    pytest.importorskip("photon_rust_core")
    assert len(API) == 2 and "pt.Learn(" in API[1]
    namespace: dict = {}
    exec(API[0], namespace)
    exec(API[1], namespace)
    result = namespace["result"]
    pinned = result["learn"]["items"][0]["pinned"]
    assert pinned.startswith("Learn(target = FwdRet(5), features = [") and pinned in capsys.readouterr().out
    rust = pt.run_backtest_advanced_fast(namespace["strategy"], namespace["data"],
                                         options={"feature_providers": [namespace["mom_z"]],
                                                  "learn": [namespace["pred"]], "core": "rust_only"})
    assert rust["core_path"] == "rust"
    assert len(rust["trades"]) == len(result["trades"]) > 0
