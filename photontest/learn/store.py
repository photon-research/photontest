# SPDX-License-Identifier: MIT
"""Learn fit store: one ``<key>.json.gz`` file per refit and learner, so a later run reuses fits it already made.

The key is a sha256 hex digest of exactly what a fit used (``photontest.learn.fit`` builds it). A file holds the
store format, the key, the caller's ``meta`` (plain JSON) and the fitted models. ``ridge`` and ``logistic`` keep
``mean``, ``scale``, ``coef``, ``intercept`` and ``converged`` as JSON numbers, which read back exactly. ``trees``
keeps LightGBM's own model text and ``xgboost`` XGBoost's JSON model, which predict bit for bit the same after a
reload. Only learners in ``learners.STORED`` are kept. No pickle. An auto search's validation scores are an entry
with no models and the scores in ``meta``.

Safety: a file is used only when it unzips, parses as JSON, names the same key and store format, and every model
entry has the expected structure: a known learner with its yes/no flag (``ridge`` numeric, ``logistic`` yes/no), a
whole ``rows`` from 0 up, ``mean``, ``scale`` and ``coef`` as lists of one length and a numeric ``intercept``, or for
``trees`` and ``xgboost`` model text whose sha256 matches the one saved with it. The caller's ``check``
(``load(key, check=...)``) then sees the models and ``meta`` and raises to reject them. Anything else is a miss and
the file is deleted; model text is never handed to LightGBM or XGBoost before its checksum matches (a cut-off model
text can abort the process). A file that cannot be read (``OSError``) is a miss and is left alone. A save writes a
temporary file ``<key>.<random>.tmp`` in the store folder and moves it into place with ``os.replace``, so a reader
sees a whole file or none, also when several threads save the same key.

Location: ``get_cache_dir("learn_fits")`` (it follows ``PHOTONTEST_DATA_DIR``). ``PHOTONTEST_LEARN_STORE`` set to a
folder moves the store; ``off`` turns it off (nothing is read or written). Both are read on every call. ``evict`` and
``clean`` touch only the names the store writes (``<sha256 hex>.json.gz`` and its temporary files), so a shared
folder keeps everything else.

Size: at most ``PHOTONTEST_LEARN_STORE_MAX_GB`` (default 2, in units of 10^9 bytes). A hit touches the file's modified
time, and ``evict`` (once at the end of each walk-forward) deletes the least recently used fits first until the store
fits, plus temporary files older than an hour. It warns when the fits saved or read since the last ``evict`` are
bigger than the cap on their own, because the next run then has to refit some of them. A cap that is not a number
from 0 up warns and uses the default.
"""
from __future__ import annotations

from contextlib import suppress
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np

from photontest.learn import learners
from photontest.utils.paths import get_cache_dir

FORMAT = 2
DEFAULT_MAX_GB = 2.0
#: A temporary file this old is left over from a save that died.
STALE_TMP_SECONDS = 3600
SUFFIX = ".json.gz"

_KEY = re.compile(r"[0-9a-f]{64}")
_FIT_NAME = re.compile(r"[0-9a-f]{64}\.json\.gz")
_TMP_NAME = re.compile(r"[0-9a-f]{64}\.[a-z0-9_]{8}\.tmp")   # tempfile.mkstemp(prefix=f"{key}.", suffix=".tmp")
_run_lock = threading.Lock()
_run_bytes = 0


def store_dir() -> Path | None:
    """The store folder (created), or None when ``PHOTONTEST_LEARN_STORE`` is ``off``."""
    value = os.environ.get("PHOTONTEST_LEARN_STORE", "").strip()
    if value.lower() == "off":
        return None
    if not value:
        return get_cache_dir("learn_fits")
    path = Path(value).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path(key: str) -> Path | None:
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError(f"Learn fit store: a key is a sha256 hex digest, got {key!r}")
    folder = store_dir()
    return None if folder is None else folder / f"{key}{SUFFIX}"


def _count(size: int) -> None:
    global _run_bytes
    with _run_lock:
        _run_bytes += size


def _encode(fitted: learners.Fitted) -> dict[str, Any]:
    out: dict[str, Any] = {"model": fitted.model, "binary": bool(fitted.binary), "rows": int(fitted.rows),
                           "converged": bool(fitted.converged)}
    if fitted.model not in learners.STORED:
        raise ValueError(f"model = {fitted.model} has no safe saved format")
    if fitted.booster is not None or fitted.model == "xgboost":
        text = (fitted.booster.model_to_string(num_iteration=-1) if fitted.booster is not None
                else bytes(fitted.estimator.save_raw(raw_format="json")).decode("utf-8"))
        out.update(booster=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
    else:
        out.update(mean=fitted.mean.tolist(), scale=fitted.scale.tolist(), coef=fitted.coef.tolist(),
                   intercept=float(fitted.intercept))
    return out


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _decode(entry: dict[str, Any]) -> learners.Fitted:
    """The fitted model of one entry; ValueError when the entry does not have the structure ``_encode`` writes."""
    model, binary, rows, converged = entry["model"], entry["binary"], entry["rows"], entry["converged"]
    if (model not in learners.STORED or not isinstance(binary, bool) or not isinstance(converged, bool)
            or not isinstance(rows, int) or isinstance(rows, bool) or rows < 0
            or (model in ("ridge", "logistic") and binary != (model == "logistic"))):
        raise ValueError("a model entry with another learner, flag or row count")
    if model in ("trees", "xgboost"):
        text = entry["booster"]
        if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != entry["sha256"]:
            raise ValueError("tree model text that does not match its checksum")
        if model == "trees":
            booster = learners._lightgbm(binary).Booster(model_str=text)
            return learners.Fitted(model, binary, rows, converged=converged, booster=booster)
        booster = learners._xgboost(binary).Booster()
        booster.load_model(bytearray(text.encode("utf-8")))
        booster.set_param({"nthread": 1})
        return learners.Fitted(model, binary, rows, converged=converged, estimator=booster)
    mean, scale, coef = (np.array(entry[name], dtype=np.float64) for name in ("mean", "scale", "coef"))
    if mean.ndim != 1 or not mean.shape == scale.shape == coef.shape or not _is_number(entry["intercept"]):
        raise ValueError("linear model arrays of different lengths or a missing intercept")
    if not (np.isfinite(mean).all() and np.isfinite(coef).all() and np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("linear model numbers that are not finite, or a scale that is not positive")
    return learners.Fitted(model, binary, rows, mean=mean, scale=scale, coef=coef,
                           intercept=float(entry["intercept"]), converged=converged)


def load(key: str, check: Callable[[list[learners.Fitted], Any], None] | None = None
         ) -> tuple[list[learners.Fitted], Any] | None:
    """(models, meta) saved under ``key``, or None on a miss. A damaged file, or one ``check(models, meta)`` rejects
    by raising, is deleted; one that cannot be read is left alone."""
    path = _path(key)
    if path is None:
        return None
    try:
        raw = path.read_bytes()
    except OSError:   # gone, or not readable by this user (a shared folder): a miss
        return None
    try:
        doc = json.loads(gzip.decompress(raw))
        if doc["format"] != FORMAT or doc["key"] != key:
            raise ValueError("another key or store format")
        models, meta = [_decode(entry) for entry in doc["models"]], doc["meta"]
        if check is not None:
            check(models, meta)
    except Exception:   # unreadable or not the expected entry, for any reason: refit and write it again
        with suppress(OSError):
            path.unlink()
        return None
    with suppress(OSError):
        os.utime(path)
    _count(len(raw))
    return models, meta


def save(key: str, models: Sequence[learners.Fitted], meta: Any) -> None:
    """Save ``models`` and ``meta`` (plain JSON) under ``key``; nothing when the store is off."""
    path = _path(key)
    if path is None:
        return
    doc = {"format": FORMAT, "key": key, "meta": meta, "models": [_encode(fitted) for fitted in models]}
    data = gzip.compress(json.dumps(doc, separators=(",", ":")).encode("utf-8"), compresslevel=6, mtime=0)
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{key}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise
    _count(len(data))


def _max_bytes() -> float:
    value = os.environ.get("PHOTONTEST_LEARN_STORE_MAX_GB", "").strip()
    if not value:
        return DEFAULT_MAX_GB * 1e9
    try:
        gb = float(value)
    except ValueError:
        gb = float("nan")
    if not gb >= 0:
        warnings.warn(f"Learn fit store: PHOTONTEST_LEARN_STORE_MAX_GB={value!r} is not a number of GB from 0 up; "
                      f"using the default {DEFAULT_MAX_GB:g}", UserWarning, stacklevel=3)
        gb = DEFAULT_MAX_GB
    return gb * 1e9


def _own(folder: Path, pattern: re.Pattern) -> list[Path]:
    """The files in ``folder`` whose names the store writes (``pattern``); nothing else is ever touched."""
    return [path for path in folder.iterdir() if pattern.fullmatch(path.name)]


def _size_and_time(path: Path) -> tuple[int, float] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_size, stat.st_mtime


def evict() -> None:
    """Trim the store to its cap, least recently used first, and delete stale temporary files."""
    global _run_bytes
    with _run_lock:
        run, _run_bytes = _run_bytes, 0
    folder = store_dir()
    if folder is None:
        return
    cap = _max_bytes()
    if run > cap:
        warnings.warn(f"Learn fit store: this run's fits ({run / 1e9:.2f} GB) are bigger than the store cap "
                      f"({cap / 1e9:.2f} GB), so later runs refit some of them; raise PHOTONTEST_LEARN_STORE_MAX_GB",
                      UserWarning, stacklevel=2)
    now = time.time()
    for path in _own(folder, _TMP_NAME):
        found = _size_and_time(path)
        if found is not None and now - found[1] > STALE_TMP_SECONDS:
            path.unlink(missing_ok=True)
    fits = []
    for path in _own(folder, _FIT_NAME):
        found = _size_and_time(path)
        if found is not None:
            fits.append((found[1], found[0], path))
    total = sum(size for _, size, _ in fits)
    for _, size, path in sorted(fits, key=lambda fit: fit[0]):
        if total <= cap:
            break
        path.unlink(missing_ok=True)
        total -= size


def clean() -> tuple[int, int]:
    """Delete every fit and temporary file the store wrote: (fits deleted, bytes freed)."""
    folder = store_dir()
    if folder is None:
        return 0, 0
    fits = freed = 0
    for path in [*_own(folder, _FIT_NAME), *_own(folder, _TMP_NAME)]:
        found = _size_and_time(path)
        if found is None:
            continue
        path.unlink(missing_ok=True)
        freed += found[0]
        fits += path.name.endswith(SUFFIX)
    return fits, freed
