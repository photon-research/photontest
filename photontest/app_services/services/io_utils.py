"""Small I/O helpers used by GUI services (atomic writes)."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Optional
import json
import os


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write text atomically (best-effort) by writing a temp file then replacing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def atomic_write_json(path: Path, data: Any, indent: int = 2, chmod: Optional[int] = None) -> None:
    """Write JSON atomically (best-effort)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        if chmod is not None:
            # Restrict the temporary inode before writing secrets; replace keeps its mode.
            os.chmod(tmp, chmod)
        json.dump(data, f, indent=indent, default=str)
    tmp.replace(path)









