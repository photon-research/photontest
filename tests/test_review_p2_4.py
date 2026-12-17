from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.check_engine_broad_catches import check


ROOT = Path(__file__).resolve().parents[1]


def _key(path: str, function: str, source: str) -> str:
    handler = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ExceptHandler)
    )
    from tools.check_engine_broad_catches import _body_hash  # the checker's own (Python-version-proof) hash

    return f"{path}::{function}::{_body_hash(handler)}::1"


def test_engine_broad_catch_key_survives_line_move_and_flags_body_change(tmp_path: Path) -> None:
    engine = tmp_path / "photontest" / "engine"
    engine.mkdir(parents=True)
    source = "def work():\n    try:\n        run()\n    except Exception:\n        fallback()\n"
    (engine / "sample.py").write_text(source, encoding="utf-8")
    key = _key("photontest/engine/sample.py", "work", source)
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(
        f"{key} | broad_exception | defensive_conversion | reviewed fallback\n",
        encoding="utf-8",
    )

    (engine / "sample.py").write_text("\n" + source, encoding="utf-8")
    assert check(engine, manifest, repo=tmp_path) == []

    (engine / "sample.py").write_text(source.replace("fallback()", "raise ValueError()"), encoding="utf-8")
    errors = check(engine, manifest, repo=tmp_path)
    assert len(errors) == 2
    assert all("sample.py::work::" in error for error in errors)


def test_adding_identical_broad_catch_fails_closed(tmp_path: Path) -> None:
    engine = tmp_path / "photontest" / "engine"
    engine.mkdir(parents=True)
    source = "def work():\n    try:\n        run()\n    except Exception:\n        fallback()\n"
    sample = engine / "sample.py"
    sample.write_text(source, encoding="utf-8")
    manifest = tmp_path / "manifest.txt"
    key = _key("photontest/engine/sample.py", "work", source)
    manifest.write_text(
        f"{key} | broad_exception | defensive_conversion | reviewed fallback\n",
        encoding="utf-8",
    )

    sample.write_text(source + "    try:\n        run_again()\n    except Exception:\n        fallback()\n", encoding="utf-8")
    errors = check(engine, manifest, repo=tmp_path)
    assert len(errors) == 1
    assert errors[0].endswith("unclassified broad_exception")
    assert errors[0].endswith("::2: unclassified broad_exception")


def test_app_services_tests_collected_without_nicegui(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("review_test_conftest", ROOT / "tests" / "conftest.py")
    assert spec is not None and spec.loader is not None
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)
    monkeypatch.setattr(conftest, "_HAS_NICEGUI", False, raising=False)
    paths = sorted((ROOT / "tests").glob("test_gui_*.py"))
    assert paths
    assert all(conftest.pytest_ignore_collect(path, SimpleNamespace()) is not True for path in paths)

    class Item:
        def __init__(self) -> None:
            self.added: list[object] = []

        def get_closest_marker(self, name: str):
            return pytest.mark.gui if name == "gui" else None

        def add_marker(self, marker: object) -> None:
            self.added.append(marker)

    item = Item()
    config = SimpleNamespace(getoption=lambda _name: False)
    conftest.pytest_collection_modifyitems(config, [item])
    assert item.added == []


def test_gui_app_services_collect_when_nicegui_is_unavailable(tmp_path: Path) -> None:
    blocker = tmp_path / "no_nicegui"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import builtins\n"
        "_import = builtins.__import__\n"
        "def _without_nicegui(name, *args, **kwargs):\n"
        "    if name == 'nicegui' or name.startswith('nicegui.'):\n"
        "        raise ModuleNotFoundError(\"No module named 'nicegui'\", name='nicegui')\n"
        "    return _import(name, *args, **kwargs)\n"
        "builtins.__import__ = _without_nicegui\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(blocker), str(ROOT)))
    gui_tests = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_gui_*.py"))

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *gui_tests],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "tests collected" in result.stdout
    assert all(Path(path).name in result.stdout for path in gui_tests)
