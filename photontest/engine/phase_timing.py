"""Opt-in phase timing recorder for Photon engine diagnostics."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator


_METADATA_SUM_KEYS = {
    "allocator_fallback_count",
    "candidate_entries",
    "non_vectorized_path_count",
    "scheduled_entries",
    "retry_pass_count",
}
_METADATA_DICT_SUM_KEYS = {
    "allocator_sizing_budget_clip_counts",
    "allocator_sizing_qty_type_counts",
    "allocator_sizing_quantity_source_counts",
}
_METADATA_VALUE_COUNT_KEYS = {
    "allocation_phase",
}
# Keep progress current without serializing the growing record list on every bar.
_INCREMENTAL_FLUSH_INTERVAL_SEC = 5.0


def _memory_mb() -> dict[str, float]:
    """Process resident memory now and its peak so far (Linux /proc; peak only on macOS; none on Windows)."""
    try:
        import resource
    except ImportError:  # Windows
        return {}

    out = {"peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)}
    try:
        with open("/proc/self/statm") as handle:
            out["rss_mb"] = round(int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, IndexError):
        pass
    return out


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return repr(value)


def _metadata_value_count_key(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def _record_metadata_rollups(record: dict[str, Any], metadata: dict[str, Any]) -> None:
    for key in _METADATA_SUM_KEYS:
        value = metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        sums = record.setdefault("metadata_sums", {})
        sums[key] = round(float(sums.get(key, 0.0)) + float(value), 6)

    for key in _METADATA_DICT_SUM_KEYS:
        value = metadata.get(key)
        if not isinstance(value, dict):
            continue
        dict_sums = record.setdefault("metadata_dict_sums", {}).setdefault(key, {})
        for item_key, item_value in value.items():
            if isinstance(item_value, bool) or not isinstance(item_value, (int, float)):
                continue
            safe_key = str(item_key)
            dict_sums[safe_key] = round(
                float(dict_sums.get(safe_key, 0.0)) + float(item_value),
                6,
            )

    for key in _METADATA_VALUE_COUNT_KEYS:
        if key not in metadata:
            continue
        counts = record.setdefault("metadata_value_counts", {}).setdefault(key, {})
        value_key = _metadata_value_count_key(metadata.get(key))
        counts[value_key] = int(counts.get(value_key, 0)) + 1


class PhaseTimingRecorder:
    """Write incremental phase timing JSON when a diagnostic path is supplied."""

    def __init__(
        self,
        path: Any | None,
        *,
        engine: str = "photon",
        flush_policy: str = "incremental",
    ) -> None:
        self.enabled = bool(path)
        self.path = Path(str(path)).expanduser() if path else None
        self.engine = str(engine)
        self.flush_policy = (
            str(flush_policy).strip().lower()
            if str(flush_policy).strip().lower() in {"incremental", "final"}
            else "incremental"
        )
        self.status = "running"
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self._start_perf = time.perf_counter()
        self._last_flush_perf = float("-inf")
        self.records: list[dict[str, Any]] = []
        self.aggregates: dict[str, dict[str, Any]] = {}
        self._flush_incremental()

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self._start_perf, 6)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": "photontest.phase_timing",
            "schema_version": 1,
            "engine": self.engine,
            "status": self.status,
            "started_at_utc": self.started_at_utc,
            "total_elapsed_sec": self._elapsed(),
            "records": self.records,
            "aggregates": self.aggregates,
        }

    def _flush(self) -> None:
        if not self.enabled or self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._payload(), indent=2, sort_keys=True) + "\n"
        tmp = self.path.with_name(f"{self.path.name}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        try:
            tmp.replace(self.path)
        except OSError:
            self.path.write_text(payload, encoding="utf-8")
            try:
                tmp.unlink()
            except OSError:
                pass

    def _flush_incremental(self) -> None:
        now = time.perf_counter()
        if (
            self.flush_policy == "incremental"
            and now - self._last_flush_perf >= _INCREMENTAL_FLUSH_INTERVAL_SEC
        ):
            self._flush()
            self._last_flush_perf = now

    def checkpoint(self, phase: str, **metadata: Any) -> None:
        if not self.enabled:
            return
        record: dict[str, Any] = {
            "phase": str(phase),
            "status": "completed",
            "started_elapsed_sec": self._elapsed(),
            "elapsed_sec": 0.0,
        }
        if metadata:
            record["metadata"] = _json_safe(metadata)
        self.records.append(record)
        self._flush_incremental()

    def aggregate(self, phase: str, elapsed_sec: float, **metadata: Any) -> None:
        if not self.enabled:
            return
        key = str(phase)
        elapsed = max(0.0, float(elapsed_sec))
        record = self.aggregates.setdefault(
            key,
            {
                "phase": key,
                "count": 0,
                "elapsed_sec": 0.0,
                "max_elapsed_sec": 0.0,
            },
        )
        record["count"] = int(record["count"]) + 1
        record["elapsed_sec"] = round(float(record["elapsed_sec"]) + elapsed, 6)
        record["max_elapsed_sec"] = round(max(float(record["max_elapsed_sec"]), elapsed), 6)
        if metadata:
            record["metadata"] = _json_safe(metadata)
            _record_metadata_rollups(record, metadata)

    @contextmanager
    def phase(self, phase: str, **metadata: Any) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        record: dict[str, Any] = {
            "phase": str(phase),
            "status": "running",
            "started_elapsed_sec": self._elapsed(),
        }
        if metadata:
            record["metadata"] = _json_safe(metadata)
        self.records.append(record)
        phase_start = time.perf_counter()
        self._flush_incremental()
        try:
            yield
        except BaseException as exc:
            record["status"] = "failed"
            record["elapsed_sec"] = round(time.perf_counter() - phase_start, 6)
            record["error_type"] = type(exc).__name__
            record["error_message"] = str(exc)[:1000]
            self.status = "failed"
            self._flush()
            raise
        else:
            record["status"] = "completed"
            record["elapsed_sec"] = round(time.perf_counter() - phase_start, 6)
            record.update(_memory_mb())
            self._flush_incremental()

    def finish(self, status: str = "completed") -> None:
        if not self.enabled:
            return
        self.status = str(status)
        self._flush()


__all__ = ["PhaseTimingRecorder"]
