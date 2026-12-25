"""Shared PhotonTest settings that Desk shows and edits: the default data for RTS scripts."""

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/settings", tags=["settings"])


class DefaultDataUpdate(BaseModel):
    # A CSV or Parquet file, a folder of CSV files, or yahoo:SPY,QQQ; empty or null clears the setting.
    path: str | None = None


def _default_data_state() -> dict:
    """The saved setting, and the default a run uses now (PHOTONTEST_DEFAULT_DATA wins over the setting)."""
    from photontest.app_services.domain.settings import load_default_data_setting
    from photontest.rts_check import resolve_default_data

    try:
        effective, error = resolve_default_data(), None
    except (ValueError, json.JSONDecodeError) as exc:
        effective, error = None, str(exc)
    return {"default_data": load_default_data_setting(), "effective": effective, "error": error}


@router.get("/default-data")
def get_default_data() -> dict:
    return _default_data_state()


@router.put("/default-data")
def put_default_data(body: DefaultDataUpdate) -> dict:
    """Save ``default_data`` in the shared settings file (the one the CLI, MCP and runs read)."""
    from photontest.app_services.domain.settings import settings_path
    from photontest.data import yahoo_symbols
    from photontest.rts_check import resolve_default_data

    value = None
    if yahoo_symbols(body.path):
        value = {"kind": "yahoo", "symbols": yahoo_symbols(body.path)}
    elif body.path and body.path.strip():
        path = Path(body.path.strip()).expanduser().resolve()
        if not path.exists():
            raise HTTPException(status_code=422, detail=f"{path} does not exist")
        if path.is_file() and path.suffix.casefold() not in {".csv", ".txt", ".parquet", ".pq"}:
            raise HTTPException(status_code=422, detail="Default data must be a CSV or Parquet file, or a folder of CSV files")
        kind = "parquet" if path.suffix.casefold() in {".parquet", ".pq"} else "csv"
        value = {"kind": kind, "path": str(path)}
        resolve_default_data(value)  # the same shape check every run makes
    target = settings_path()
    try:
        settings = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"Cannot read {target}: {exc}") from exc
    if not isinstance(settings, dict):
        raise HTTPException(status_code=500, detail=f"{target} is not a settings object")
    # Only this key changes: the file's other settings (metrics, ui, …) stay as they are.
    settings["default_data"] = value
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    os.replace(temp, target)
    return _default_data_state()


class EveningUpdate(BaseModel):
    on: bool
    # Where messages go: an ntfy topic or a chat's webhook. "" for none; null keeps the one there is, which is never shown.
    address: str | None = None


@router.get("/evening")
def get_evening() -> dict:
    """The evening run by itself: {on, next start, host its messages go to, unsent, ready: a script was given, page}."""
    from urllib.parse import urlsplit

    from photontest.orders import evening, evening_alone

    folder = evening.default_folder()
    state, page = evening_alone.read(folder), folder / "today.txt"
    return {"on": state["on"], "next": evening_alone.next_start(folder) if state["on"] else None,
            "host": urlsplit(state["address"] or "").hostname, "unsent": bool(state["unsent"]),
            "ready": bool(evening.load(folder)["scripts"]) or any((folder / "follow").glob("*.json")),
            "page": page.read_text(encoding="utf-8") if page.is_file() else None}


@router.put("/evening")
def put_evening(body: EveningUpdate) -> dict:
    from photontest.orders import evening, evening_alone

    try:
        said = evening_alone.switch(evening.default_folder(), body.on, body.address)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {**get_evening(), "said": said}
