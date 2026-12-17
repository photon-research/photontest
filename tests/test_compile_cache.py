"""The shared numba compile cache must miss rather than ever seed stale compiled code (tools/compile_cache.py)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

import pytest

spec = importlib.util.spec_from_file_location(
    "compile_cache", Path(__file__).resolve().parents[1] / "tools" / "compile_cache.py")
compile_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compile_cache)

SOURCES = {
    "photontest/__init__.py": "from . import engine\n",
    "photontest/engine/__init__.py": "",
    "photontest/engine/kernel.py": "import numba\nfrom photontest.engine.dep import VALUE\n",
    "photontest/engine/dep.py": "from ..contract import LIMIT\nVALUE = LIMIT + 1\n",
    "photontest/contract.py": "LIMIT = 41\n",
    "photontest/lazy_target.py": "HIDDEN = 1\n",
    "photontest/outside.py": "print('not imported by compiled code')\n",
}
CACHE = {
    "photontest/engine/__pycache__/kernel.run-3.py312.nbi": b"index",
    "photontest/engine/__pycache__/kernel.run-3.py312.1.nbc": b"compiled code",
    "photontest/engine/__pycache__/core_sources.stamp": b"stamp",
}


def write_tree(root: Path) -> Path:
    for relative, text in SOURCES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def compile_fake(tree: Path, extra: bytes = b"") -> None:
    time.sleep(0.02)  # file times tick coarsely; the cache must read as newer than the sources
    for relative, content in CACHE.items():
        path = tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content + extra)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(compile_cache, "STORE", tmp_path / "store")
    for name in [name for name in os.environ if name.startswith("NUMBA_")]:
        monkeypatch.delenv(name)
    return tmp_path / "store"


@pytest.fixture
def published(tmp_path, store):
    tree = write_tree(tmp_path / "built")
    compile_fake(tree)
    assert compile_cache.publish(tree).startswith("published")
    return tree


def entry_of(store: Path) -> Path:
    return next(path for path in store.iterdir() if not path.name.startswith(".tmp-"))


def edit(path: Path, old: str, new: str) -> None:
    path.write_text(path.read_text().replace(old, new))


@pytest.mark.parametrize("relative", ["photontest/contract.py", "photontest/engine/dep.py"])
def test_one_byte_change_in_a_dependency_misses(tmp_path, published, relative):
    tree = write_tree(tmp_path / "other")
    path = tree / relative
    path.write_bytes(path.read_bytes().replace(b"1", b"2", 1))
    outcome, _ = compile_cache.seed(tree)
    assert outcome.startswith("miss")
    assert not list(tree.rglob("*.nbc"))


def test_change_outside_the_closure_hits(tmp_path, published):
    tree = write_tree(tmp_path / "other")
    edit(tree / "photontest/outside.py", "not imported", "still not imported")
    assert compile_cache.seed(tree)[0].startswith("hit")
    assert (tree / "photontest/engine/__pycache__/kernel.run-3.py312.1.nbc").read_bytes() == b"compiled code"


def test_a_new_import_joins_the_closure(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    assert "photontest/outside.py" not in compile_cache.closure(tree)
    edit(tree / "photontest/contract.py", "LIMIT = 41", "from .outside import *\nLIMIT = 41")
    assert "photontest/outside.py" in compile_cache.closure(tree)


def test_string_imports_and_parent_packages_are_in_the_closure(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    assert "photontest/lazy_target.py" not in compile_cache.closure(tree)
    (tree / "photontest/__init__.py").write_text(
        "import importlib\nLAZY = {'x': 'lazy_target'}\n"
        "def __getattr__(name):\n    return importlib.import_module('.' + LAZY[name], __name__)\n")
    found = compile_cache.closure(tree)
    assert {"photontest/lazy_target.py", "photontest/__init__.py", "photontest/engine/__init__.py"} <= set(found)


def test_unparseable_package_file_is_a_miss_and_cannot_publish(tmp_path, published):
    tree = write_tree(tmp_path / "other")
    (tree / "photontest/outside.py").write_text("def broken(:\n")
    outcome, key = compile_cache.seed(tree)
    assert outcome.startswith("miss") and key is None
    compile_fake(tree)
    assert compile_cache.publish(tree).startswith("not published")


@pytest.mark.parametrize("change", ["version", "setting"])
def test_version_or_numba_setting_change_misses(tmp_path, published, monkeypatch, change):
    tree = write_tree(tmp_path / "other")
    if change == "version":
        real = compile_cache.metadata.version
        monkeypatch.setattr(compile_cache.metadata, "version",
                            lambda name: "9.9.9" if name == "llvmlite" else real(name))
    else:
        monkeypatch.setenv("NUMBA_OPT", "1")
    assert compile_cache.seed(tree)[0].startswith("miss")


def test_thread_settings_do_not_change_the_key(tmp_path, store, monkeypatch):
    tree = write_tree(tmp_path / "tree")
    key = compile_cache.compute_key(tree)[0]
    monkeypatch.setenv("NUMBA_NUM_THREADS", "1")
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "workqueue")
    assert compile_cache.compute_key(tree)[0] == key


def test_publish_refused_when_a_cache_file_is_older_than_a_source(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    compile_fake(tree)
    time.sleep(0.02)
    (tree / "photontest/contract.py").write_text("LIMIT = 42\n")
    assert "older than a source" in compile_cache.publish(tree)
    assert not store.exists() or not list(store.iterdir())


def test_publish_refused_when_a_source_is_restored_with_an_old_date(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    path = tree / "photontest/contract.py"
    old = path.stat()
    compile_fake(tree)
    time.sleep(0.02)
    path.write_text("LIMIT = 42\n")
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))  # what `cp -p` or `rsync -t` would leave
    assert path.stat().st_mtime_ns < (tree / next(iter(CACHE))).stat().st_mtime_ns
    assert "older than a source" in compile_cache.publish(tree)


def test_publish_refused_when_the_key_or_a_source_changed_during_the_lane(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    key = compile_cache.compute_key(tree)[0]
    edit(tree / "photontest/contract.py", "41", "42")
    compile_fake(tree)
    assert "changed during the lane" in compile_cache.publish(tree, expect_key=key)
    edit(tree / "photontest/contract.py", "42", "41")  # back to the same content, but touched during the lane
    since = time.time_ns() - 60_000_000_000
    compile_fake(tree)
    assert "touched during the lane" in compile_cache.publish(tree, expect_key=key, since_ns=since)


def test_publish_refused_for_code_compiled_outside_the_closure(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    compile_fake(tree)
    (tree / "photontest/__pycache__").mkdir()
    (tree / "photontest/__pycache__/outside.fn-1.py312.nbi").write_bytes(b"index")
    assert "outside the closure" in compile_cache.publish(tree)


def test_seed_restores_source_times_and_drops_a_stale_pyc(tmp_path, published):
    tree = write_tree(tmp_path / "other")
    stale_pyc = tree / "photontest/__pycache__/contract.cpython-312.pyc"
    stale_pyc.parent.mkdir()
    stale_pyc.write_bytes(b"old bytecode")
    assert compile_cache.seed(tree)[0].startswith("hit")
    for relative in compile_cache.closure(tree):
        assert (tree / relative).stat().st_mtime_ns == (published / relative).stat().st_mtime_ns
    assert not stale_pyc.exists()


def test_seed_replaces_the_old_cache_and_the_result_can_publish(tmp_path, published):
    tree = write_tree(tmp_path / "other")
    old = tree / "photontest/engine/__pycache__/kernel.gone-9.py312.nbi"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"stale index")
    assert compile_cache.seed(tree)[0].startswith("hit")
    assert not old.exists()
    assert compile_cache.publish(tree).startswith("already stored")


def test_editing_a_seeded_file_never_changes_the_store(tmp_path, store, published):
    tree = write_tree(tmp_path / "other")
    compile_cache.seed(tree)
    seeded = tree / "photontest/engine/__pycache__/kernel.run-3.py312.1.nbc"
    with seeded.open("r+b") as handle:
        handle.write(b"XXXX")
    stored = entry_of(store) / "files" / seeded.relative_to(tree)
    assert stored.read_bytes() == b"compiled code"
    assert not os.path.samefile(seeded, stored)


@pytest.mark.parametrize("damage", ["no_manifest", "bad_json", "wrong_key", "missing_file", "same_size_corruption",
                                    "escaping_path"])
def test_damaged_store_entry_falls_back_cold(tmp_path, store, published, damage):
    entry = entry_of(store)
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data = entry / "files" / next(name for name in manifest["files"] if name.endswith(".nbc"))
    if damage == "no_manifest":  # an interrupted publish
        manifest_path.unlink()
    elif damage == "bad_json":
        manifest_path.write_text("{")
    elif damage == "wrong_key":
        manifest["key"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    elif damage == "missing_file":
        data.unlink()
    elif damage == "same_size_corruption":
        data.write_bytes(b"X" * data.stat().st_size)
    else:
        manifest["files"]["photontest/../../evil.nbc"] = {"sha256": "0", "size": 1}
        manifest_path.write_text(json.dumps(manifest))
    tree = write_tree(tmp_path / "other")
    before = {path: path.stat().st_mtime_ns for path in tree.rglob("*.py")}
    assert compile_cache.seed(tree)[0].startswith("miss")
    if damage == "same_size_corruption":  # removed, so the next clean lane can publish a good entry
        assert not entry.exists()
    assert not [path for path in tree.rglob("*") if path.is_file() and path.suffix not in (".py",)]
    assert {path: path.stat().st_mtime_ns for path in tree.rglob("*.py")} == before


def test_failure_while_going_live_leaves_no_seeded_file(tmp_path, published, monkeypatch):
    tree = write_tree(tmp_path / "other")
    real = os.replace
    calls = []

    def failing_replace(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("disk trouble")
        real(source, target)

    monkeypatch.setattr(compile_cache.os, "replace", failing_replace)
    with pytest.raises(OSError):
        compile_cache.seed(tree)
    assert not [path for path in tree.rglob("*") if path.is_file() and path.suffix != ".py"]


def test_numba_cache_dir_skips_seed_and_publish(tmp_path, published, monkeypatch):
    tree = write_tree(tmp_path / "other")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "elsewhere"))
    assert compile_cache.seed(tree) == ("skipped: NUMBA_CACHE_DIR is set", None)
    assert not list(tree.rglob("*.nbc"))
    assert compile_cache.publish(published).startswith("skipped")


def test_replaces_an_entry_only_with_more_compiled_bytes(tmp_path, store, published):
    entry = entry_of(store)
    before = (entry / "manifest.json").read_bytes()
    compile_fake(published)
    assert compile_cache.publish(published).startswith("already stored")
    assert (entry / "manifest.json").read_bytes() == before
    compile_fake(published, extra=b" and more")
    assert compile_cache.publish(published).startswith("published")
    assert json.loads((entry / "manifest.json").read_text())["compiled_bytes"] > json.loads(before)["compiled_bytes"]


def test_two_publishers_leave_one_whole_entry(tmp_path, store, published, monkeypatch):
    rival = write_tree(tmp_path / "rival")
    for relative in SOURCES:
        os.utime(rival / relative, ns=(0, (published / relative).stat().st_mtime_ns))
    compile_fake(rival, extra=b" more")
    real_rename = os.rename
    raced = []

    def rename_after_rival(source, target):
        if not raced and Path(source).name.startswith(".tmp-") and not Path(source).name.startswith(".tmp-trash"):
            raced.append(True)
            shutil.rmtree(target)  # the entry vanishes, then a rival publishes it first
            monkeypatch.setattr(compile_cache.os, "rename", real_rename)
            assert compile_cache.publish(rival).startswith("published")
            monkeypatch.setattr(compile_cache.os, "rename", rename_after_rival)
        return real_rename(source, target)

    compile_fake(published, extra=b" much more compiled code")
    monkeypatch.setattr(compile_cache.os, "rename", rename_after_rival)
    assert compile_cache.publish(published).startswith("published")
    monkeypatch.setattr(compile_cache.os, "rename", real_rename)
    entry = entry_of(store)
    manifest = json.loads((entry / "manifest.json").read_text())
    for relative, info in manifest["files"].items():
        assert (entry / "files" / relative).stat().st_size == info["size"]
    assert not [path for path in store.iterdir() if path.name.startswith(".tmp-")]


def test_store_keeps_the_newest_keys(tmp_path, store):
    tree = write_tree(tmp_path / "tree")
    for number in range(compile_cache.KEEP_KEYS + 2):
        (tree / "photontest/contract.py").write_text(f"LIMIT = {number}\n")
        compile_fake(tree)
        assert compile_cache.publish(tree).startswith("published")
        time.sleep(0.01)
    entries = [path for path in store.iterdir() if not path.name.startswith(".tmp-")]
    assert len(entries) == compile_cache.KEEP_KEYS
    assert compile_cache.compute_key(tree)[0] in {path.name for path in entries}


def test_only_an_empty_tree_may_publish_after_warmup(tmp_path, store):
    empty = write_tree(tmp_path / "empty")
    assert compile_cache.seed(empty)[1] is not None  # a miss in a clean tree: warmup alone will fill it

    used = write_tree(tmp_path / "used")
    compile_fake(used)  # may hold code compiled during an earlier test run
    assert compile_cache.seed(used)[1] is None


def test_a_seeded_tree_never_publishes(tmp_path, published):
    tree = write_tree(tmp_path / "seeded")
    outcome, key = compile_cache.seed(tree)
    assert outcome.startswith("hit") and key is None


def test_publish_from_the_command_line_needs_the_lane_key(tmp_path, store, monkeypatch, capsys):
    tree = write_tree(tmp_path / "tree")
    compile_fake(tree)
    monkeypatch.setattr("sys.argv", ["compile_cache.py", "publish", "--tree", str(tree)])
    with pytest.raises(SystemExit) as stopped:
        compile_cache.main()
    assert stopped.value.code == 2 and not store.exists()


def test_an_edit_during_seed_goes_cold_and_keeps_the_store(tmp_path, published, store, monkeypatch):
    tree = write_tree(tmp_path / "edited")
    dependency = tree / "photontest/contract.py"
    real_clone, edited = compile_cache._clone, []

    def clone_then_edit(source, target):
        real_clone(source, target)
        if not edited:  # same size, so only the content tells it apart
            edited.append(True)
            dependency.write_text("LIMIT = 42\n")

    monkeypatch.setattr(compile_cache, "_clone", clone_then_edit)
    outcome, key = compile_cache.seed(tree)

    assert "changed while seeding" in outcome and key is None
    assert compile_cache._cache_files(tree) == []
    assert not [path for path in tree.rglob("*.seed.*")]
    assert dependency.read_text() == "LIMIT = 42\n"
    assert dependency.stat().st_mtime_ns > (tmp_path / "built/photontest/contract.py").stat().st_mtime_ns
    assert (entry_of(store) / "manifest.json").is_file()  # the store entry was good
