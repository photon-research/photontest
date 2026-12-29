"""Library browser service — root management, directory scanning, file loading,
and reading/writing authored .rts files in place."""
import ast
import hashlib
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


def default_scripts_dir() -> Path:
    """Where new scripts go when the user has no scripts folder (PHOTONDESK_SCRIPTS_DIR overrides it)."""
    env = os.environ.get("PHOTONDESK_SCRIPTS_DIR")
    return Path(env).expanduser() if env else Path.home() / "PhotonTest" / "scripts"


# The first-run script without the quickstart's prices: the new-script template on a bundled synthetic daily dataset.
# With them (`photontest quickstart` saved them in this folder) the first run opens the Classic ETF Portfolio instead.
STARTER_SCRIPT = "first_strategy.rts"
STARTER_DATA = "demo_data/demo_daily.csv"


class LibraryService:
    BUILTIN_LABEL = "Built-in Examples"
    BUILTIN_RTS_LABEL = "RTS Examples"
    DEFAULT_ROOT_LABEL = "Scripts"

    def __init__(self, conn: sqlite3.Connection, builtin_examples_path: Path | None = None,
                 builtin_rts_path: Path | None = None):
        self._conn = conn
        self._builtin_path = builtin_examples_path or self._resolve_builtin_path("dsl_strategies")
        self._builtin_rts_path = builtin_rts_path or self._resolve_builtin_path("rts")
        self._builtin_id = "builtin"
        self._builtin_rts_id = "builtin-rts"

    @staticmethod
    def _resolve_builtin_path(folder: str) -> Path:
        env = os.environ.get("PHOTONDESK_EXAMPLES_DIR") if folder == "dsl_strategies" else None
        if env:
            return Path(env).resolve()
        p = Path(__file__).resolve()
        for parent in p.parents:
            for candidate in (parent / "examples" / folder, parent / "photontest" / "examples" / folder):
                if candidate.is_dir():  # a source checkout, else the scripts the installed package ships
                    return candidate
        return Path("examples", folder).resolve()

    def list_roots(self) -> list[dict]:
        """The user's scripts folder first (once it exists), then their other folders, then the examples."""
        default = self.default_root()["path"]
        rows = self._conn.execute("SELECT id, label, path FROM library_roots").fetchall()
        return [self._root(*row) for row in sorted(rows, key=lambda row: row["path"] != default)] + [
            self._root(root_id, label, str(path), builtin=True)
            for root_id, label, path in (
                (self._builtin_rts_id, self.BUILTIN_RTS_LABEL, self._builtin_rts_path),
                (self._builtin_id, self.BUILTIN_LABEL, self._builtin_path),
            )
            if path.is_dir()
        ]

    @staticmethod
    def _root(root_id: str, label: str, path: str, builtin: bool = False) -> dict:
        return {"id": root_id, "label": label, "path": path, "builtin": builtin, "accessible": Path(path).is_dir()}

    def add_root(self, path: str, label: str) -> dict:
        """Add a library folder; one already there is returned as it is."""
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"'{path}' is not a valid directory")
        if self._root_at(resolved) is None:
            self._conn.execute(
                "INSERT INTO library_roots (id, label, path, builtin, created_at) VALUES (?, ?, ?, 0, ?) "
                "ON CONFLICT(path) DO NOTHING",  # added by another call since the look above
                (str(uuid.uuid4()), label, str(resolved), datetime.now(timezone.utc).isoformat()),
            )
            self._conn.commit()
        return self._root_at(resolved)

    def _root_at(self, path: Path) -> dict | None:
        row = self._conn.execute(
            "SELECT id, label, path FROM library_roots WHERE path = ?", (str(path),)
        ).fetchone()
        return self._root(*row) if row else None

    def default_root(self, create: bool = False) -> dict:
        """The default scripts folder ({path, root}); root is null until the folder exists (``create`` makes it)."""
        path = default_scripts_dir().resolve()
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return {"path": str(path), "root": self.add_root(str(path), self.DEFAULT_ROOT_LABEL) if path.is_dir() else None}

    def starter_script(self) -> dict:
        """The first-run script in the default scripts folder: the Classic ETF Portfolio when `photontest quickstart`
        has saved its prices there, else the synthetic starter (each written when missing). `run_on_open` when it is
        still the shipped example, so Desk runs it once on its first start: a copy the user edited is never run."""
        from photontest import quickstart as demo

        has_prices = (default_scripts_dir() / demo.DATA_FILE).is_file()
        example = demo.SCRIPT if has_prices else demo.SCRIPT.with_name(STARTER_SCRIPT)
        loaded = self._open_example_copy(example)
        text, _ = read_rts_file(example)
        return {**loaded, "run_on_open": loaded["source_text"] == text}

    @staticmethod
    def _quickstart_scripts() -> dict[str, Path]:
        """The first-run scripts, listed with the RTS examples."""
        from photontest import quickstart as demo

        return {path.name: path for path in (demo.SCRIPT.with_name(STARTER_SCRIPT), demo.SCRIPT)}

    @staticmethod
    def _write_quickstart_prices(folder: Path, script_name: str) -> None:
        """The prices a first-run script reads, when they are not in ``folder`` yet: synthetic, or from Yahoo Finance."""
        from photontest import quickstart as demo

        if script_name != STARTER_SCRIPT:
            if not (folder / demo.DATA_FILE).is_file():
                try:
                    demo.data.download(folder / demo.DATA_FILE)
                except demo.QuickstartDataError as exc:
                    raise ValueError(f"Its prices could not be downloaded. Try again later. {exc}") from exc
            return
        data = folder / STARTER_DATA
        if not data.exists():
            from photontest.data_sources.public_demo import daily_demo

            frame = daily_demo("2015-01-01", "2024-12-31").reset_index()
            frame = frame.rename(columns={"date": "Date", "symbol": "Symbol", "O": "Open", "H": "High",
                                          "L": "Low", "C": "Close", "V": "Volume"})
            data.parent.mkdir(parents=True, exist_ok=True)
            frame[["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]].to_csv(
                data, index=False, float_format="%.4f", date_format="%Y-%m-%d")

    def remove_root(self, root_id: str) -> None:
        if root_id in (self._builtin_id, self._builtin_rts_id):
            raise ValueError("Cannot remove built-in root")
        row = self._conn.execute("SELECT builtin FROM library_roots WHERE id = ?", (root_id,)).fetchone()
        if row is None:
            raise ValueError(f"Root '{root_id}' not found")
        if row["builtin"]:
            raise ValueError("Cannot remove built-in root")
        self._conn.execute("DELETE FROM library_roots WHERE id = ?", (root_id,))
        self._conn.commit()

    def _get_root_path(self, root_id: str) -> Path:
        if root_id == self._builtin_id:
            return self._builtin_path
        if root_id == self._builtin_rts_id:
            return self._builtin_rts_path
        row = self._conn.execute("SELECT path FROM library_roots WHERE id = ?", (root_id,)).fetchone()
        if row is None:
            raise ValueError(f"Root '{root_id}' not found")
        return Path(row["path"])

    # --- Browse ---

    _SKIP_DIRS = {"__pycache__"}
    _SKIP_FILES = {"__init__.py"}
    _ALLOWED_EXTS = {".py", ".pts", ".rts"}

    def browse(self, root_id: str) -> dict:
        root_path = self._get_root_path(root_id)
        if not root_path.is_dir():
            raise ValueError(f"Root directory not found: {root_path}")
        tree = self._scan_dir(root_path, root_path)
        if root_id == self._builtin_rts_id:
            tree["children"] = [self._scan_file(p, p.parent) for p in self._quickstart_scripts().values()] + tree["children"]
        return tree

    def _scan_dir(self, dir_path: Path, root_path: Path) -> dict:
        dirs, files = [], []
        try:
            entries = sorted(dir_path.iterdir(), key=lambda e: e.name.lower())
        except PermissionError:
            entries = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if entry.name in self._SKIP_DIRS:
                    continue
                child = self._scan_dir(entry, root_path)
                if child["children"]:
                    dirs.append(child)
            elif entry.is_file() and entry.suffix in self._ALLOWED_EXTS:
                if entry.name in self._SKIP_FILES:
                    continue
                files.append(self._scan_file(entry, root_path))
        rel = str(dir_path.relative_to(root_path)) if dir_path != root_path else ""
        return {
            "name": dir_path.name if dir_path != root_path else "",
            "path": rel,
            "type": "dir",
            "children": dirs + files,
        }

    def _scan_file(self, file_path: Path, root_path: Path) -> dict:
        rel = str(file_path.relative_to(root_path))
        ext = file_path.suffix
        meta = {"name": file_path.name, "path": rel, "type": "file", "file_format": ext.lstrip(".")}
        try:
            head = file_path.read_text(encoding="utf-8", errors="ignore")[:2048]
        except OSError:
            return meta
        if ext == ".py":
            meta.update(self._extract_py_browse_meta(head))
        elif ext == ".pts":
            meta.update(self._extract_pts_browse_meta(head))
        elif ext == ".rts":
            count = len(re.findall(r"^Strategy:", head, re.MULTILINE | re.IGNORECASE))
            if count:
                meta["strategy_count"] = count
        return meta

    @staticmethod
    def _extract_py_browse_meta(head: str) -> dict:
        result = {}
        m = re.match(r'^"""(.*?)"""', head, re.DOTALL)
        if not m:
            m = re.match(r"^'''(.*?)'''", head, re.DOTALL)
        if m:
            lines = m.group(1).strip().splitlines()
            if lines:
                result["title"] = lines[0].strip()
            if len(lines) > 1:
                result["description"] = lines[1].strip()
        if re.search(r"^strategies\s*=", head, re.MULTILINE):
            count = len(re.findall(r"AdvancedStrategy\(", head))
            result["strategy_count"] = max(count, 2)
        elif re.search(r"^strategy\s*=", head, re.MULTILINE):
            result["strategy_count"] = 1
        return result

    # --- Load ---

    def load(self, root_id: str | None, rel_path: str) -> dict:
        """A file of a library folder, or without ``root_id`` the file of that whole path."""
        if root_id is None:
            whole = Path(os.path.expanduser(rel_path))
            if not whole.is_absolute() or whole.suffix not in self._ALLOWED_EXTS:
                raise ValueError("Give the whole path of an .rts, .pts or .py file")
            root_path, rel_path = whole.resolve().parent, whole.resolve().name
        else:
            root_path = self._get_root_path(root_id)
        if root_id == self._builtin_rts_id and rel_path in self._quickstart_scripts():
            return self._open_example_copy(self._quickstart_scripts()[rel_path])
        file_path = (root_path / rel_path).resolve()
        if not file_path.is_relative_to(root_path):
            raise ValueError(f"Path '{rel_path}' is outside root directory")
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if root_id == self._builtin_rts_id and file_path.suffix == ".rts":
            return self._open_example_copy(file_path)
        if file_path.suffix == ".rts":
            # Authored RTS opens as written; run_rts resolves its relative
            # data, Include and export paths from the file's own location.
            text, stamp = read_rts_file(file_path)
            return {
                "portfolio_config": None, "source_text": text, "source_format": "rts",
                "origin_path": str(file_path), "origin_file": stamp,
                "metadata": {"title": file_path.stem, "description": "", "strategy_count": 0, "file_path": rel_path},
                "error": None,
            }
        raw = file_path.read_text(encoding="utf-8")
        if file_path.suffix == ".pts":
            return self._load_pts(raw, rel_path)
        elif file_path.suffix == ".py":
            return self._load_py(raw, rel_path)
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    def _open_example_copy(self, example: Path) -> dict:
        """A built-in RTS example opens as the user's own copy (examples/ in the default
        scripts folder; the first-run scripts in the folder itself, beside their prices),
        so edits never write into the installed examples. An earlier copy is kept as it is."""
        root = self.default_root(create=True)["root"]
        folder, rel = Path(root["path"]), Path("examples") / example.name
        if example in self._quickstart_scripts().values():
            rel = Path(example.name)
            self._write_quickstart_prices(folder, example.name)
        copy = folder / rel
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(example.read_bytes())
        return self.load(root["id"], str(rel))

    def create_script(self, root_id: str, rel_path: str, text: str) -> dict:
        """Write a new .rts file inside a user library root and load it."""
        if root_id in (self._builtin_id, self._builtin_rts_id):
            raise ValueError("New scripts go in one of your own library folders, not the built-in examples")
        root_path = self._get_root_path(root_id).resolve()
        rel = rel_path.strip()
        if not rel.lower().endswith(".rts"):
            rel += ".rts"
        file_path = (root_path / rel).resolve()
        if not file_path.is_relative_to(root_path) or file_path == root_path:
            raise ValueError(f"'{rel_path}' is outside the library folder")
        if file_path.exists():
            raise FileExistsError(f"{rel} already exists")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
        return self.load(root_id, str(file_path.relative_to(root_path)))

    def _load_pts(self, raw: str, rel_path: str) -> dict:
        from photontest.pts_parser import parse_pts
        try:
            config_dict, _notes = parse_pts(raw)
        except Exception as exc:
            return {
                "portfolio_config": None, "source_text": raw, "source_format": "pts",
                "metadata": {"title": Path(rel_path).stem, "description": "", "strategy_count": 0, "file_path": rel_path},
                "error": str(exc),
            }
        return {
            "portfolio_config": config_dict, "source_text": raw, "source_format": "pts",
            "metadata": {
                "title": config_dict.get("name", Path(rel_path).stem),
                "description": config_dict.get("description", ""),
                "strategy_count": len(config_dict.get("strategies", [])),
                "file_path": rel_path,
            },
            "error": None,
        }

    def _load_py(self, raw: str, rel_path: str) -> dict:
        try:
            strategies, symbols, engine_options, docstring = self._extract_py_ast(raw)
        except Exception as exc:
            return {
                "portfolio_config": None, "source_text": raw, "source_format": "py",
                "metadata": {"title": Path(rel_path).stem, "description": "", "strategy_count": 0, "file_path": rel_path},
                "error": f"AST extraction failed: {exc}",
            }
        if not strategies:
            return {
                "portfolio_config": None, "source_text": raw, "source_format": "py",
                "metadata": {
                    "title": Path(rel_path).stem,
                    "description": docstring.split("\n")[0] if docstring else "",
                    "strategy_count": 0, "file_path": rel_path,
                },
                "error": "No AdvancedStrategy definitions found",
            }
        doc_lines = (docstring or "").strip().splitlines()
        title = doc_lines[0].strip() if doc_lines else Path(rel_path).stem
        desc = ("Only the rules are sure to come from this .py file. Its costs, options, capital, dates and data were not read, or only in part: "
                "set them here. " + (doc_lines[1].strip() if len(doc_lines) > 1 else "")).strip()
        config = {
            "name": title if len(strategies) > 1 else strategies[0].get("name", title),
            "description": desc,
            "strategies": strategies,
            "initial_capital": 100000,
            "data_source": "",
            "start_date": "2020-01-01",
            "end_date": "2024-01-01",
            # No benchmark by default: a yfinance benchmark downloads on every run.
            "benchmark_source": "",
            "engine_options": engine_options or {},
        }
        from photontest.pts_writer import write_pts
        try:
            source_text = write_pts(config)
        except Exception:
            source_text = raw
        return {
            "portfolio_config": config, "source_text": source_text, "source_format": "pts",
            "metadata": {
                "title": title, "description": desc, "symbols": symbols,
                "engine_options": engine_options, "strategy_count": len(strategies),
                "file_path": rel_path,
            },
            "error": None,
        }

    def _extract_py_ast(self, source: str) -> tuple[list[dict], list[str] | None, dict | None, str]:
        """Returns (strategies, symbols, engine_options, docstring)."""
        tree = ast.parse(source)
        docstring = ast.get_docstring(tree) or ""
        named_strategies: dict[str, dict] = {}
        strategies_list_names: list[str] = []
        symbols: list[str] | None = None
        engine_options: dict | None = None
        for node in ast.iter_child_nodes(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            if isinstance(node.value, ast.Call) and self._is_advanced_strategy_call(node.value):
                named_strategies[name] = self._extract_strategy_kwargs(node.value)
            elif name == "strategies" and isinstance(node.value, ast.List):
                strategies_list_names = [
                    elt.id for elt in node.value.elts if isinstance(elt, ast.Name)
                ]
            elif name == "SYMBOLS" and isinstance(node.value, ast.List):
                symbols = [
                    elt.value for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
            elif name == "ENGINE_OPTIONS" and isinstance(node.value, ast.Dict):
                engine_options = {}
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                        engine_options[k.value] = v.value
        if strategies_list_names:
            ordered = [named_strategies[n] for n in strategies_list_names if n in named_strategies]
        elif "strategy" in named_strategies:
            ordered = [named_strategies["strategy"]]
        else:
            ordered = list(named_strategies.values())
        return ordered, symbols, engine_options, docstring

    @staticmethod
    def _is_advanced_strategy_call(call: ast.Call) -> bool:
        func = call.func
        if isinstance(func, ast.Name) and func.id == "AdvancedStrategy":
            return True
        if isinstance(func, ast.Attribute) and func.attr == "AdvancedStrategy":
            return True
        return False

    @staticmethod
    def _extract_strategy_kwargs(call: ast.Call) -> dict:
        _DEFAULTS = {
            "name": "Unnamed", "side": "long", "entry_setup": "", "exit_rule": "",
            "setup_score": None, "max_positions": 5, "qty_type": "percent", "quantity": 0.2,
            "slippage": None, "indicators": [], "group": None,
            "entry_limit": None, "entry_stop": None, "exit_limit": None, "exit_stop": None,
            "quantity_expr": None,
        }
        result = dict(_DEFAULTS)
        for kw in call.keywords:
            if kw.arg is None:
                continue
            if isinstance(kw.value, ast.Constant):
                result[kw.arg] = kw.value.value
            else:
                result[kw.arg] = ast.unparse(kw.value)
        return result

    @staticmethod
    def _extract_pts_browse_meta(head: str) -> dict:
        result = {}
        m = re.search(r"^Portfolio:\s*(.+)", head, re.MULTILINE)
        if m:
            result["title"] = m.group(1).strip()
        m = re.search(r"^Strategy:\s*(.+)", head, re.MULTILINE)
        if m:
            result["description"] = f"Strategy: {m.group(1).strip()}"
        strategy_count = len(re.findall(r"^Strategy:", head, re.MULTILINE))
        if strategy_count:
            result["strategy_count"] = strategy_count
        return result


# --- Authored .rts files edited in place ---------------------------------
#
# A session opened from an .rts file records the file as it was read (its
# "stamp": encoding, line ending, mtime, size, sha256). Saving writes the
# editor text back in the same encoding and line ending with an atomic replace,
# and refuses when the file changed on disk since then.


class RtsFileChanged(Exception):
    """The file on disk is not the one the session read (or it is gone)."""

    def __init__(self, disk_text: str | None):
        self.disk_text = disk_text
        super().__init__("The file changed on disk since it was opened" if disk_text is not None
                         else "The file is no longer on disk")


class RtsNeedsUtf8(Exception):
    """The text has characters the file's Windows-1252 encoding cannot store."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        super().__init__("Windows-1252 cannot store: " + " ".join(chars))


def _stamp(data: bytes, stat: os.stat_result, encoding: str) -> dict:
    return {
        "encoding": encoding,
        "newline": "\r\n" if b"\r\n" in data else "\n",
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def read_rts_file(path: Path) -> tuple[str, dict]:
    """The editor text (newlines as \\n) and the stamp of an .rts file.

    Decoded by the importer's own rule (UTF-8, else Windows-1252). The stamp is
    taken before the text is read: a write in between shows as a change on disk.
    """
    from photontest.rts_import import _read_rts_text

    stat = path.stat()
    data = path.read_bytes()
    text, ansi = _read_rts_text(path)
    return text.replace("\r\n", "\n"), _stamp(data, stat, "cp1252" if ansi else "utf-8")


def rts_file_state(path: Path, stamp: dict | None, base_sha: str | None = None) -> str:
    """'same' when the file is still the one the editor read, else 'changed' or 'missing'.

    ``base_sha`` is the file the editor last loaded, saved or reloaded (one
    window's view); without it the session's stamp stands in.
    """
    try:
        stat = path.stat()
    except FileNotFoundError:
        return "missing"
    stamp = stamp or {}
    expected = base_sha or stamp.get("sha256")
    if not expected:
        return "changed"
    if (stamp.get("sha256") == expected and stat.st_mtime_ns == stamp.get("mtime_ns")
            and stat.st_size == stamp.get("size")):
        return "same"
    return "same" if hashlib.sha256(path.read_bytes()).hexdigest() == expected else "changed"


def _file_format(path: Path, stamp: dict) -> tuple[str, str]:
    """Encoding and line ending to write: the stamp's, else the file's own as it is now."""
    if stamp.get("encoding") and stamp.get("newline"):
        return stamp["encoding"], stamp["newline"]
    if not path.exists():
        return "utf-8", "\n"
    _, found = read_rts_file(path)
    return found["encoding"], found["newline"]


def save_rts_file(path: Path, text: str, stamp: dict | None, *, base_sha: str | None = None,
                  force: bool = False, to_utf8: bool = False) -> dict:
    """Write ``text`` over ``path`` in the file's own encoding and line ending.

    Raises RtsFileChanged when the file is not the one the editor read
    (``base_sha``, else the stamp; unless ``force``), RtsNeedsUtf8 when a
    character does not fit Windows-1252 (unless ``to_utf8``). A session with no
    stamp keeps the file's current encoding and line ending. Returns the new stamp.
    """
    stamp = stamp or {}
    if not force and rts_file_state(path, stamp, base_sha) != "same":
        disk_text = read_rts_file(path)[0] if path.exists() else None
        raise RtsFileChanged(disk_text)
    file_encoding, newline = _file_format(path, stamp)
    encoding = "utf-8" if to_utf8 else file_encoding
    body = text.replace("\r\n", "\n")
    if newline == "\r\n":
        body = body.replace("\n", "\r\n")
    try:
        data = body.encode(encoding)
    except UnicodeEncodeError:
        bad = sorted({ch for ch in body if not _encodes(ch, encoding)})
        raise RtsNeedsUtf8(bad) from None
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return _stamp(data, path.stat(), encoding)


def copy_rts_file(path: Path, text: str, stamp: dict | None) -> tuple[Path, dict]:
    """Write ``text`` to a new file beside ``path``, "name (copy).rts", as ``path`` is written; the file and its stamp."""
    number = 1
    while (copy := path.with_name(f"{path.stem} (copy{f' {number}' if number > 1 else ''}){path.suffix}")).exists():
        number += 1
    if not stamp and path.exists():
        stamp = read_rts_file(path)[1]
    try:
        return copy, save_rts_file(copy, text, stamp, force=True)
    except RtsNeedsUtf8:
        return copy, save_rts_file(copy, text, stamp, force=True, to_utf8=True)


def _encodes(ch: str, encoding: str) -> bool:
    try:
        ch.encode(encoding)
    except UnicodeEncodeError:
        return False
    return True
