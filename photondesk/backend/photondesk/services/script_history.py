"""Script history: every version of an .rts file, kept in a private git repository.

One bare repository per scripts root under ``<DATA_DIR>/script_history/<root-id>.git``
(``root-id`` is a hash of the root's path, so Desk and the MCP server find the same
one). It is written only with git plumbing (hash-object, update-index on a private
index file, write-tree, commit-tree, update-ref) under its own ``GIT_DIR``, a fixed
author and no user or system git config, so the scripts folder and any repository
in it are never touched. History is only ever appended: a restore is a new version.

A version is stored as the editor's text (UTF-8, ``\\n`` line ends); the commit
subject says who changed it: "desk", "agent" or "outside edit". Tags and a note
for a version live in a git note on its commit (``refs/notes/desk``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from photontest.utils.atomic_io import owner_only

from photondesk.config import DATA_DIR

log = logging.getLogger(__name__)

HISTORY_DIR = DATA_DIR / "script_history"
BRANCH = "refs/heads/main"
NOTES = "refs/notes/desk"
EDITORS = ("desk", "agent", "outside edit")
_IDENTITY = {"NAME": "PhotonDesk", "EMAIL": "photondesk@localhost"}


class HistoryError(RuntimeError):
    """The history repository could not be read or written (git missing, ...)."""


def _env(repo: Path, index: str | None = None) -> dict[str, str]:
    # Drop every inherited GIT_* variable (a hook's GIT_DIR or GIT_WORK_TREE
    # would point at someone else's repository) and read no user/system config.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_DIR=str(repo), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT="0")
    for role in ("AUTHOR", "COMMITTER"):
        for key, value in _IDENTITY.items():
            env[f"GIT_{role}_{key}"] = value
    if index:
        env["GIT_INDEX_FILE"] = index
    return env


@functools.lru_cache(maxsize=1)
def _git_unusable() -> str | None:
    """Why git cannot run here, or None. On macOS /usr/bin/git is a stub until the Command Line Tools are installed,
    and running it opens an install dialog: ask xcode-select instead, which never shows one."""
    git = shutil.which("git")
    if git is None:
        return "git is not installed"
    if sys.platform == "darwin" and os.path.realpath(git) == "/usr/bin/git":
        try:
            tools = subprocess.run(["xcode-select", "-p"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            tools = False
        if not tools:
            return "git needs the Xcode Command Line Tools (run: xcode-select --install)"
    return None


def _run(repo: Path, args, data: bytes | None = None, index: str | None = None):
    unusable = _git_unusable()
    if unusable:
        raise HistoryError(unusable)
    try:
        return subprocess.run(["git", *args], cwd=repo, env=_env(repo, index), input=data,
                              capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HistoryError(f"git could not run: {exc}") from exc


def _git(repo: Path, *args: str, data: bytes | None = None, index: str | None = None,
         check: bool = True) -> str:
    """git's output (stripped); "" when it failed and ``check`` is off."""
    done = _run(repo, args, data, index)
    if done.returncode != 0:
        if check:
            raise HistoryError(done.stderr.decode("utf-8", "replace").strip() or f"git {args[0]} failed")
        return ""
    return done.stdout.decode("utf-8", "replace").strip()


def read_text(path: Path) -> str:
    """The file as the editor shows it: the importer's decoding, ``\\n`` line ends."""
    from photontest.rts_import import _read_rts_text

    return _read_rts_text(path)[0].replace("\r\n", "\n")


def _repo_path(root: Path) -> Path:
    return HISTORY_DIR / (hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16] + ".git")


def _locate(path: Path, roots=()) -> tuple[Path, Path, str]:
    """(repository, scripts root, path inside it) for a script; the repository may not exist yet.

    The nearest folder above the file that already has a repository keeps it, so
    Desk and an agent with a wider or narrower root share one history; else the
    deepest of ``roots`` holding the file; else the file's own folder.
    """
    path = Path(path).resolve()
    for folder in path.parents:
        repo = _repo_path(folder)
        if repo.is_dir():
            return repo, folder, path.relative_to(folder).as_posix()
    holders = [Path(r).expanduser().resolve() for r in roots or ()]
    holders = [r for r in holders if path.is_relative_to(r) and r != path]
    root = max(holders, key=lambda r: len(r.parts)) if holders else path.parent
    return _repo_path(root), root, path.relative_to(root).as_posix()


def _init(repo: Path, root: Path) -> None:
    if not repo.is_dir():
        repo.parent.mkdir(parents=True, exist_ok=True)
        _git(repo.parent, "init", "--bare", "--quiet", "--template=", "--initial-branch=main", str(repo))
        (repo / "description").write_text(f"PhotonDesk script history of {root}\n", encoding="utf-8")
    owner_only(repo)


def _existing(path: Path) -> tuple[Path, str] | None:
    """(repository, path inside it) when the script has any history."""
    repo, _, rel = _locate(Path(path))
    return (repo, rel) if repo.is_dir() and _head(repo) else None


def _head(repo: Path) -> str | None:
    return _git(repo, "rev-parse", "--quiet", "--verify", BRANCH + "^{commit}", check=False) or None


def _blob_at(repo: Path, commit: str, rel: str) -> str | None:
    return _git(repo, "rev-parse", "--quiet", "--verify", f"{commit}:{rel}", check=False) or None


def blob_id(text: str) -> str:
    """The git object id ``text`` has (the same in every repository)."""
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def commit_text(path: Path, text: str, editor: str, *, roots=(), detail: str = "") -> str | None:
    """Record ``text`` as the newest version of ``path``. Returns the commit id.

    Nothing is written when the text equals the newest version already; that
    version's commit is returned instead.
    """
    if editor not in EDITORS:
        raise ValueError(f"editor must be one of {EDITORS}")
    repo, root, rel = _locate(Path(path), roots)
    _init(repo, root)
    blob = _git(repo, "hash-object", "-w", "--stdin", data=text.encode("utf-8"))
    for _ in range(5):
        parent = _head(repo)
        if parent and _blob_at(repo, parent, rel) == blob:
            return latest_commit(repo, rel)
        with tempfile.TemporaryDirectory(prefix="photondesk-history-") as tmp:
            index = os.path.join(tmp, "index")
            if parent:
                _git(repo, "read-tree", parent, index=index)
            _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}", index=index)
            tree = _git(repo, "write-tree", index=index)
        args = ["commit-tree", tree, "-m", editor, "-m", f"{rel}" + (f"\n\n{detail}" if detail else "")]
        if parent:
            args[2:2] = ["-p", parent]
        commit = _git(repo, *args)
        # Compare-and-swap: another writer (Desk thread, MCP process) in between retries.
        if _run(repo, ["update-ref", BRANCH, commit, parent or ""]).returncode == 0:
            return commit
    raise HistoryError("Another writer kept changing the script history; try again")


def record_file(path: Path, editor: str, *, roots=(), detail: str = "") -> str | None:
    """Record the file as it is on disk now (``outside edit`` when found changed)."""
    path = Path(path)
    if not path.is_file():
        return None
    return commit_text(path, read_text(path), editor, roots=roots, detail=detail)


def record_quietly(path, editor: str, *, roots=None, detail: str = "") -> str | None:
    """``record_file`` for save and load paths: history never fails a save or a load."""
    try:
        return record_file(Path(path), editor, roots=_desk_roots() if roots is None else roots, detail=detail)
    except Exception as exc:  # noqa: BLE001 - history is a side record; the save already happened
        log.warning("Script history: could not record %s (%s)", path, exc)
        return None


def _desk_roots() -> list[str]:
    """The Desk library folders (Desk callers); empty when the library is not up."""
    try:
        from photondesk.routes.library import _get_service

        return [root["path"] for root in _get_service().list_roots()]
    except Exception:  # noqa: BLE001 - only a hint for where a new repository goes
        return []


def latest_commit(repo: Path, rel: str) -> str | None:
    return _git(repo, "log", "-1", "--format=%H", BRANCH, "--", rel, check=False) or None


def versions(path: Path) -> list[dict]:
    """Every version of the script, newest first: number, commit, blob, editor, time, tags, note."""
    found = _existing(path)
    if found is None:
        return []
    repo, rel = found
    out = _git(repo, "log", "--raw", "--no-abbrev", "--notes=" + NOTES,
               "--format=%x1e%H%x1f%cI%x1f%s%x1f%b%x1f%N%x1f", BRANCH, "--", rel)
    rows = []
    for record in filter(None, out.split("\x1e")):
        commit, when, subject, body, note, raw = record.split("\x1f", 5)
        blob = next((line.split()[3] for line in raw.splitlines()
                     if line.startswith(":") and line.split("\t", 1)[-1] == rel), None)
        try:
            meta = json.loads(note.strip()) if note.strip() else {}
        except ValueError:
            meta = {"note": note.strip()}
        detail = body.strip().split("\n", 1)[1].strip() if "\n" in body.strip() else ""
        rows.append({"commit": commit, "blob": blob, "created_at": when, "editor": subject.strip(),
                     "detail": detail, "tags": list(meta.get("tags") or []), "note": str(meta.get("note") or "")})
    for number, row in enumerate(reversed(rows), start=1):
        row["number"] = number
    return rows


def version_text(path: Path, commit: str) -> str:
    """The text of one version of this script (KeyError when it is not one)."""
    found = _existing(path)
    if found is None or not any(v["commit"] == commit for v in versions(path)):
        raise KeyError(commit)
    repo, rel = found
    done = _run(repo, ["cat-file", "blob", f"{commit}:{rel}"])
    if done.returncode != 0:
        raise KeyError(commit)
    return done.stdout.decode("utf-8")


def set_meta(path: Path, commit: str, *, tags: list[str], note: str) -> None:
    """Replace the tags and note of one version (a git note; history is unchanged)."""
    found = _existing(path)
    if found is None or not any(v["commit"] == commit for v in versions(path)):
        raise KeyError(commit)
    repo = found[0]
    tags = sorted({t.strip() for t in tags if t and t.strip()})
    if tags or note.strip():
        _git(repo, "notes", "--ref=" + NOTES, "add", "-f", "-m",
             json.dumps({"tags": tags, "note": note.strip()}, ensure_ascii=False), commit)
    else:
        _git(repo, "notes", "--ref=" + NOTES, "remove", "--ignore-missing", commit)


def run_fields(path: Path, text: str) -> dict:
    """The run's script version: ``script_commit`` when ``text`` is a version's
    exact text, else ``script_base_commit`` (an unsaved edit of the newest version).

    The file is looked at first, so an outside edit becomes a version before the
    run is matched against it.
    """
    try:
        record_file(Path(path), "outside edit", roots=_desk_roots())
        rows = versions(Path(path))
    except Exception as exc:  # noqa: BLE001 - a run never fails over its history label
        log.warning("Script history: no version for the run of %s (%s)", path, exc)
        return {}
    if not rows:
        return {}
    blob = blob_id(text.replace("\r\n", "\n"))
    exact = next((row for row in rows if row["blob"] == blob), None)
    if exact is not None:
        return {"script_commit": exact["commit"]}
    return {"script_base_commit": rows[0]["commit"]}


def changed_numbers(path: Path, a_text: str, b_text: str) -> dict:
    """Script numbers (W4 ``list_numbers``) that differ from version a to version b.

    A number is matched by its item name (``Strategy.Key`` or the Parameter) and
    its order within that item, not by line, so a moved line is not a change.
    """
    from photontest.rts_variants import list_numbers

    def keyed(text):
        counts: dict[str, int] = {}
        rows = {}
        for row in list_numbers(path, source_text=text):
            label = row["name"].rsplit("@", 1)[0]
            counts[label] = counts.get(label, 0) + 1
            rows[(label, counts[label])] = row
        return rows

    a, b = keyed(a_text), keyed(b_text)
    out = []
    for key in list(a) + [k for k in b if k not in a]:
        was, now = a.get(key), b.get(key)
        if was is not None and now is not None and was["value"] == now["value"]:
            continue
        label = key[0] if (key[0], 2) not in a and (key[0], 2) not in b else f"{key[0]} #{key[1]}"
        out.append({"name": label, "a": was["value"] if was else None, "b": now["value"] if now else None,
                    "a_line": was["line"] if was else None, "b_line": now["line"] if now else None})
    return {"changed": out}
