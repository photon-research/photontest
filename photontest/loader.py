"""Unified strategy file loader/saver for .json, .pts, and .rts.

Module invariants:
- `load_raw()` needs no `PortfolioConfig`, so it stays dependency-free.
- `load()` wraps `load_raw()` via lazy `PortfolioConfig` import from
  `photontest.app_services`, so core never depends on a GUI package.
- `.rts` conversion notes are collected in `LoadResult.notes` and logged from `load()` / `load_with_notes()`.
"""

from __future__ import annotations

import json
import copy
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from photontest.config_schema import (
    ConfigError,
    ConfigNote,
    LoadResult,
    UpgradeResult,
    has_errors,
    upgrade_legacy_portfolio,
    validate_portfolio_dict,
)
from photontest.utils.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)


def _log_notes(notes: list[ConfigNote]) -> None:
    for n in notes:
        msg = "[%s] %s: %s" % (n.level, n.path, n.message)
        if n.level == "error":
            logger.error(msg)
        elif n.level in ("warning", "deprecation"):
            logger.warning(msg)
        else:
            logger.info(msg)


def load_raw(path: str | Path, strict: bool = False, *, file_bindings: dict[str, str | Path] | None = None) -> LoadResult:
    """Load a portfolio file into a validated raw dict plus structured notes."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError("File not found: %s" % p)
    ext = p.suffix.lower()
    all_notes: list[ConfigNote] = []
    if file_bindings and ext != ".rts":
        raise ValueError("file_bindings are supported only for RTS files")
    if ext == ".json":
        fmt = "json"
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON strategy file must contain an object at top level")
    elif ext == ".pts":
        fmt = "pts"
        from photontest.pts_parser import parse_pts_file

        data, pts_notes = parse_pts_file(p)
        all_notes.extend(pts_notes)
    elif ext == ".rts":
        fmt = "rts"
        from photontest.rts_check import script_notes
        from photontest.rts_import import import_rts

        data, rts_notes = import_rts(p, file_bindings=file_bindings)
        all_notes.extend([*rts_notes, *script_notes(data)])
    else:
        raise ValueError("Unsupported file extension: %s. Use .json, .pts, or .rts" % ext)
    effective_strict = strict or data.get("schema_version") is not None
    validated, val_notes = validate_portfolio_dict(
        data, strict=effective_strict, source=fmt
    )
    all_notes.extend(val_notes)
    return LoadResult(
        raw=validated,
        notes=all_notes,
        source_format=fmt,
        source_path=str(p),
    )


def _raise_if_errors(notes: list[ConfigNote], path: str | Path) -> None:
    if has_errors(notes):
        msgs = [f"  [{n.path}] {n.message}" for n in notes if n.level == "error"]
        raise ConfigError(
            f"Invalid config in {path}:\n" + "\n".join(msgs)
        )


def load(path: str | Path, strict: bool = False, *, file_bindings: dict[str, str | Path] | None = None):
    """Load any supported strategy file into PortfolioConfig.

    Raises ConfigError if the config has error-level validation notes.
    Use load_raw() for diagnostic/preview access without error gating.
    """
    try:
        from photontest.app_services.domain.portfolio_config import PortfolioConfig
    except Exception as exc:
        raise ImportError(
            "photontest.load() requires photontest.app_services to be importable; "
            "use load_raw() otherwise"
        ) from exc
    result = load_raw(path, strict=strict, file_bindings=file_bindings)
    _log_notes(result.notes)
    _raise_if_errors(result.notes, path)
    return PortfolioConfig.from_dict(result.raw)


def load_with_notes(path: str | Path, strict: bool = False, *, file_bindings: dict[str, str | Path] | None = None):
    """Load file into PortfolioConfig and return validation/conversion notes.

    Raises ConfigError if the config has error-level validation notes.
    Use load_raw() for diagnostic/preview access without error gating.
    """
    try:
        from photontest.app_services.domain.portfolio_config import PortfolioConfig
    except Exception as exc:
        raise ImportError(
            "load_with_notes() requires photontest.app_services to be importable; "
            "use load_raw() otherwise"
        ) from exc
    result = load_raw(path, strict=strict, file_bindings=file_bindings)
    _log_notes(result.notes)
    _raise_if_errors(result.notes, path)
    return PortfolioConfig.from_dict(result.raw), result.notes


def save(config: Any, path: str | Path, *, validate: bool = True) -> None:
    """Save a portfolio config to .json or .pts.

    Validates the config before writing by default. Pass validate=False
    to bypass (for diagnostic/raw exports).
    Raises ConfigError if validation finds error-level issues.
    """
    p = Path(path)
    d = config.to_dict() if hasattr(config, "to_dict") else config
    if not isinstance(d, dict):
        raise ValueError("save() expects a dict or object exposing to_dict()")
    d = copy.deepcopy(d)
    if p.suffix.lower() == ".json":
        from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION

        d.setdefault("schema_version", PORTFOLIO_SCHEMA_VERSION)
    if validate:
        _, val_notes = validate_portfolio_dict(d, source="save")
        if has_errors(val_notes):
            msgs = [f"  [{n.path}] {n.message}" for n in val_notes if n.level == "error"]
            raise ConfigError("Cannot save invalid config:\n" + "\n".join(msgs))
    ext = p.suffix.lower()
    if ext == ".json":
        atomic_write_json(p, d, indent=2)
        return
    if ext == ".pts":
        from photontest.pts_writer import write_pts
        _atomic_write_bytes(p, write_pts(d).encode("utf-8"))
        return
    raise ValueError("Unsupported export format: %s. Use .json or .pts" % ext)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _next_upgrade_backup(path: Path) -> Path:
    base = path.with_suffix(path.suffix + ".pre-v1.bak")
    if not base.exists():
        return base
    index = 1
    while True:
        candidate = path.with_suffix(path.suffix + f".pre-v1.{index}.bak")
        if not candidate.exists():
            return candidate
        index += 1


def upgrade_legacy_file(path: str | Path) -> tuple[UpgradeResult, Path]:
    """Explicitly upgrade one JSON portfolio, preserving its exact prior bytes."""
    target = Path(path)
    if target.suffix.lower() != ".json":
        raise ConfigError("legacy file upgrade currently supports JSON portfolios only")
    source_bytes = target.read_bytes()
    try:
        payload = json.loads(source_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot parse legacy JSON portfolio: {exc}") from exc
    result = upgrade_legacy_portfolio(payload)
    if not result.can_save:
        messages = [
            f"[{note.path}] {note.message}"
            for note in result.notes
            if note.level == "error"
        ]
        raise ConfigError("legacy upgrade requires explicit decisions:\n" + "\n".join(messages))
    backup = _next_upgrade_backup(target)
    _atomic_write_bytes(backup, source_bytes)
    atomic_write_json(target, result.upgraded, indent=2)
    return result, backup
