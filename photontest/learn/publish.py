# SPDX-License-Identifier: MIT
"""Learn publications: the fits a live or paper deployment predicts with, written only by ``photontest learn fit``.

One publication per deployment, approved version and Learn alias, in a folder the caller names (the live layer
uses ``<live data>/learn/<deployment>/<version ref>``). It holds:

- the newest refit (cutoff ``c``) and the previous one, each with its fit store key, its models (the fit store's
  JSON form: no pickle; none for a refit that had no training cells, which forecasts nothing) and, for ``pool =
  symbol``, the symbol name of each model, so a later panel with more or fewer symbols aligns them by name, never
  by column number;
- the walk-forward forecasts of every bar up to ``c`` (the history values) with their dates and symbol names.

Files: ``<alias>-<digest>.npz`` (history values; ``allow_pickle=False``) and the pointer ``<alias>.json`` that names
it and carries the fits. Both are written to a temporary file and moved into place (``os.replace``), the npz first,
so a reader that reads the pointer once sees one whole publication. The two newest older npz files are kept beside
the current one, so a reader that read the previous pointer still finds its file; older ones are deleted.
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np

FORMAT = 1
KEEP_OLDER = 2
_ALIAS = re.compile(r"[A-Za-z_][\w.]*")


@dataclass(frozen=True)
class Publication:
    """One alias's publication as read (``read``). ``fits`` are oldest first; ``cutoff`` is the newest fit's."""

    alias: str
    cutoff: Any            # pandas Timestamp of the newest fit
    through: str           # the newest bar the fit command read (ISO text)
    spec: dict
    kind: str              # the target kind (fwdret, fwdvol, ...): how a forecast is turned back
    model: str
    fits: list[dict]       # {"cutoff", "key", "models" (encoded), "symbols" (names) or None}
    dates: Any             # pandas DatetimeIndex of the history values
    symbols: list[str]
    values: np.ndarray     # (dates, symbols) float64
    bars_digest: str | None = None   # the caller's digest of the bars the fit read, through ``through``


def _check_alias(alias: str) -> str:
    if not isinstance(alias, str) or not _ALIAS.fullmatch(alias):
        raise ValueError(f"Learn publication: {alias!r} is not a Learn alias")
    return alias


def _atomic(path: Path, data: bytes) -> None:
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def write(folder: str | Path, alias: str, *, spec: Mapping[str, Any], kind: str, through: str,
          fits: Sequence[Mapping[str, Any]], symbols: Sequence[str], dates: Any, values: np.ndarray,
          bars_digest: str | None = None) -> Path:
    """Publish one alias: ``fits`` as ``walk_forward(last_fits=...)`` returns them (``columns`` index ``symbols``),
    the history ``values`` (dates x symbols, float64) and ``bars_digest``, the caller's digest of the bars the fit
    read. Returns the pointer path."""
    import pandas as pd

    from photontest.learn.store import _encode

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _check_alias(alias)
    names = [str(symbol) for symbol in symbols]
    values = np.ascontiguousarray(values, dtype=np.float64)
    stamps = pd.DatetimeIndex(dates)
    if values.shape != (len(stamps), len(names)):
        raise ValueError(f"Learn publication '{alias}': values of shape {values.shape} for {len(stamps)} dates and "
                         f"{len(names)} symbols")
    entries = []
    for fit in fits:
        # A refit with no training cells is published too, with no models: it forecasts nothing (missing values,
        # as the backtest), so a reader never falls back to an older model for its bars.
        columns = fit.get("columns")
        entries.append({"cutoff": pd.Timestamp(fit["cutoff"]).isoformat(), "key": fit.get("key"),
                        "models": [_encode(model) for model in fit["models"]],
                        "symbols": None if columns is None else [names[j] for j in columns]})
    iso = np.asarray([stamp.isoformat() for stamp in stamps], dtype=str)
    buffer = _npz_bytes(dates=iso, symbols=np.asarray(names, dtype=str), values=values)
    npz = folder / f"{alias}-{hashlib.sha256(buffer).hexdigest()[:16]}.npz"
    if not npz.exists():
        _atomic(npz, buffer)
    pointer = {"format": FORMAT, "alias": alias, "spec": dict(spec), "kind": str(kind),
               "model": str(spec.get("model") or ""), "through": str(through),
               "cutoff": entries[-1]["cutoff"] if entries else None, "history": npz.name, "fits": entries,
               "bars_digest": bars_digest}
    path = folder / f"{alias}.json"
    _atomic(path, json.dumps(pointer, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    older = sorted((item for item in folder.glob(f"{alias}-*.npz") if item != npz),
                   key=lambda item: item.stat().st_mtime, reverse=True)
    for item in older[KEEP_OLDER:]:
        with suppress(OSError):
            item.unlink()
    return path


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def read(folder: str | Path, alias: str) -> Publication | None:
    """The alias's publication, or None when there is none. A pointer or history file that cannot be read or does
    not have the expected form raises ValueError (the caller decides; nothing is deleted)."""
    import pandas as pd

    path = Path(folder) / f"{_check_alias(alias)}.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        doc = json.loads(raw)
        if doc["format"] != FORMAT or doc["alias"] != alias or not isinstance(doc["fits"], list):
            raise ValueError("another format or alias")
        with np.load(Path(folder) / doc["history"], allow_pickle=False) as data:
            dates, symbols, values = data["dates"], data["symbols"], np.asarray(data["values"], dtype=np.float64)
        if values.shape != (len(dates), len(symbols)):
            raise ValueError("history values of another shape")
        return Publication(alias=alias, cutoff=None if doc["cutoff"] is None else pd.Timestamp(doc["cutoff"]),
                           through=str(doc["through"]), spec=dict(doc["spec"]), kind=str(doc["kind"]),
                           model=str(doc["model"]), fits=list(doc["fits"]),
                           dates=pd.DatetimeIndex(list(dates)), symbols=[str(s) for s in symbols], values=values,
                           bars_digest=doc.get("bars_digest"))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Learn publication '{alias}' in {folder} is unreadable ({type(exc).__name__}: {exc})") from exc


def decoded_fit(entry: Mapping[str, Any], symbols: Sequence[str]) -> dict[str, Any]:
    """One published fit as ``fit.predict_rows`` takes it on a panel with ``symbols``: its models decoded (a model
    text that fails its checksum or loader raises ValueError) and, for ``pool = symbol``, each model's column found
    by name (a symbol not in the panel drops its model)."""
    from photontest.learn.store import _decode

    try:
        models = [_decode(item) for item in entry["models"]]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"a published model of another form ({exc})") from exc
    except Exception as exc:   # LightGBM refusing a model text
        raise ValueError(f"a published model that does not load ({type(exc).__name__}: {exc})") from exc
    names = entry.get("symbols")
    if names is None:
        return {"models": models, "columns": None}
    where = {str(symbol): j for j, symbol in enumerate(symbols)}
    kept = [(model, where[name]) for model, name in zip(models, names) if name in where]
    return {"models": [model for model, _ in kept], "columns": [j for _, j in kept]}
