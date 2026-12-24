"""The running PhotonDesk's private files: its launch record, and the page that signs this user's browser in."""

from __future__ import annotations

from contextlib import contextmanager
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Iterator

from photontest.utils.atomic_io import write_private

from . import config

_start_code = ""


def _write_start_page(origin: str) -> None:
    global _start_code
    _start_code = secrets.token_urlsafe(24)
    write_private(config.START_PAGE, f"""<!-- PhotonDesk start code: {_start_code} -->
<!doctype html><meta charset="utf-8"><title>PhotonDesk</title>
<form method="post" action="{origin}/start"><input type="hidden" name="code" value="{_start_code}">
<button>Open PhotonDesk</button></form><script>document.forms[0].submit()</script>
""")


def use_start_code(code: str, origin: str) -> bool:
    """Whether ``code`` is the one in the start page. It works once: the page then holds the next one."""
    if not _start_code or not hmac.compare_digest(code.encode(), _start_code.encode()):
        return False
    _write_start_page(origin)
    return True


@contextmanager
def start_page(origin: str) -> Iterator[None]:
    """Keep the page that opens the Desk at ``origin``. Reading it is what shows that a browser is this user's."""
    _write_start_page(origin)
    try:
        yield
    finally:
        if config.START_PAGE.is_file() and _start_code in config.START_PAGE.read_text(encoding="utf-8"):
            config.START_PAGE.unlink()


@contextmanager
def runtime_file(
    *, url: str, port: int, capability: str, origin: str | None = None
) -> Iterator[Path]:
    """Publish launch credentials atomically, then remove only our own record."""
    path = config.DATA_DIR / "runtime.json"
    record = {"url": url, "port": port, "capability": capability, "pid": os.getpid()}
    if origin is not None:
        record["origin"] = origin
    write_private(path, json.dumps(record) + "\n")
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
