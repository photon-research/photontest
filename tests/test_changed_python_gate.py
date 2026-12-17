from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.changed_python_gate import NoPythonChangesError, build_manifest


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "gate@example.invalid")
    _git(repo, "config", "user.name", "Gate Test")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "old.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "deleted.py").write_text("DELETE_ME = True\n", encoding="utf-8")
    (repo / "README.md").write_text("initial\n", encoding="utf-8")
    _commit(repo, "base")
    return repo


def test_manifest_tracks_rename_and_delete_but_excludes_non_python(git_repo: Path) -> None:
    base = _git(git_repo, "rev-parse", "HEAD")
    _git(git_repo, "mv", "pkg/old.py", "pkg/new.py")
    (git_repo / "deleted.py").unlink()
    (git_repo / "README.md").write_text("non-python change\n", encoding="utf-8")
    head = _commit(git_repo, "rename and delete")

    manifest = build_manifest(git_repo, base=base, head=head)

    assert manifest["status"] == "passed"
    assert [(row["change"], row["path"]) for row in manifest["entries"]] == [
        ("D", "deleted.py"),
        ("R", "pkg/new.py"),
    ]
    assert manifest["entries"][1]["old_path"] == "pkg/old.py"
    assert manifest["compiled_count"] == 1
    assert all(row["path"] != "README.md" for row in manifest["entries"])
    assert manifest == build_manifest(git_repo, base=base, head=head)


def test_untracked_python_is_local_opt_in(git_repo: Path) -> None:
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "local.py").write_text("LOCAL = 1\n", encoding="utf-8")

    with pytest.raises(NoPythonChangesError, match="zero Python files"):
        build_manifest(git_repo, base=base, head=base)

    manifest = build_manifest(
        git_repo, base=base, head=base, include_untracked=True
    )
    assert manifest["changed_python_count"] == 1
    assert manifest["entries"][0]["source"] == "local_untracked"
    assert manifest["entries"][0]["compile_status"] == "passed"


def test_syntax_error_fails_with_manifest_evidence(git_repo: Path) -> None:
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "pkg" / "old.py").write_text("def broken(:\n", encoding="utf-8")
    head = _commit(git_repo, "syntax error")

    manifest = build_manifest(git_repo, base=base, head=head)

    assert manifest["status"] == "failed"
    assert manifest["compiled_count"] == 0
    assert manifest["entries"][0]["compile_status"] == "failed"
    assert "SyntaxError" in manifest["failures"][0]["error"]


def test_non_python_only_diff_is_a_zero_scan_failure(git_repo: Path) -> None:
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "README.md").write_text("docs only\n", encoding="utf-8")
    head = _commit(git_repo, "docs")

    with pytest.raises(NoPythonChangesError, match="zero Python files"):
        build_manifest(git_repo, base=base, head=head)
