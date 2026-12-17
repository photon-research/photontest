"""Private discovery record for the currently launched PhotonDesk backend."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
from typing import Iterator

from . import config


@contextmanager
def runtime_file(
    *, url: str, port: int, capability: str, origin: str | None = None
) -> Iterator[Path]:
    """Publish launch credentials atomically, then remove only our own record."""
    path = config.DATA_DIR / "runtime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"url": url, "port": port, "capability": capability, "pid": os.getpid()}
    if origin is not None:
        record["origin"] = origin
    fd, temporary = tempfile.mkstemp(prefix=".runtime-", dir=path.parent)
    try:
        # mkstemp creates mode 0600, including when replacing an older public file.
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    try:
        yield path
    finally:
        # Another launcher can replace the shared discovery record while we run.
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        else:
            if current == record:
                path.unlink(missing_ok=True)
