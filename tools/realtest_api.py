#!/usr/bin/env python3
"""Submit a RealTest fixture through the small HTTP API.

The API is intentionally treated as a job service rather than wrapped in a
general SDK.  This runner keeps the submitted request, idempotency key, job
identifier, status, native artifacts, and numeric result responses together in
one explicit output directory.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, time as clock_time
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import sys
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import uuid


TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}
RESULT_KINDS = ("trades", "summary", "scan")
SECTION_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 _-]*):(?:\s.*)?$")
SETTING_RE = re.compile(r"^\s+([A-Za-z][A-Za-z0-9_]*):\s*(.*?)\s*$")
CSV_FILE_RE = re.compile(r"^\s*CSVFile:\s*(.*?)\s*$", re.IGNORECASE)


class RunnerError(RuntimeError):
    """A user-actionable runner error."""


class AmbiguousSubmission(RunnerError):
    """The POST outcome is unknown; the caller must reconcile before retrying."""


class DeadlineExceeded(RunnerError):
    """The client deadline expired without cancelling the server job."""


@dataclass
class HTTPFailure(RunnerError):
    status: int
    body: str
    method: str
    path: str

    def __str__(self) -> str:
        detail = self.body.strip().replace("\n", " ")[:800]
        return f"HTTP {self.status} for {self.method} {self.path}: {detail}"


def _read_text(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise RunnerError(f"fixture must be UTF-8 text: {path}") from exc


def _top_level_sections(text: str) -> list[tuple[str, int, int]]:
    """Return ``(name, start, end)`` spans for unindented RTS sections."""
    starts: list[tuple[str, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        match = SECTION_RE.match(line.rstrip("\r\n"))
        if match and not line[:1].isspace():
            starts.append((match.group(1).strip(), offset))
        offset += len(line)
    if offset < len(text):
        match = SECTION_RE.match(text[offset:].rstrip("\r\n"))
        if match and not text[offset:offset + 1].isspace():
            starts.append((match.group(1).strip(), offset))
    return [
        (name, start, starts[index + 1][1] if index + 1 < len(starts) else len(text))
        for index, (name, start) in enumerate(starts)
    ]


def split_import_section(text: str) -> tuple[str, str]:
    """Split one native ``Import:`` section from an otherwise ordinary RTS.

    The returned strings retain the source text and line endings.  Nothing in
    the section is interpreted or rewritten, so native parent/source ordering
    and import settings remain the fixture's responsibility.
    """
    sections = [item for item in _top_level_sections(text) if item[0].casefold() == "import"]
    if not sections:
        raise RunnerError("fixture RTS has no Import section")
    if len(sections) != 1:
        raise RunnerError("fixture RTS must contain exactly one Import section")
    _, start, end = sections[0]
    import_script = text[start:end]
    ordinary_script = text[:start] + text[end:]
    if not ordinary_script.strip():
        raise RunnerError("fixture RTS has no ordinary script after Import")
    return import_script, ordinary_script


def _csv_basename(value: str) -> str:
    raw = value.strip().strip('"').strip("'")
    raw = raw.replace("\\", "/")
    prefix = "?scriptpath?/"
    if raw.casefold().startswith(prefix):
        raw = raw[len(prefix):]
    path = PurePosixPath(raw)
    if not raw or path.is_absolute() or len(path.parts) != 1 or path.parts[0] in {".", ".."}:
        raise RunnerError(f"CSV path must name a supplied basename: {value!r}")
    name = path.name
    if not name.lower().endswith(".csv"):
        raise RunnerError(f"CSV path is not a CSV basename: {value!r}")
    if any(char in name for char in '*?<>|:"'):
        raise RunnerError(f"CSV path contains unsupported filename characters: {value!r}")
    return name


def referenced_csv_files(import_script: str) -> list[str]:
    """Extract ordered CSV basenames referenced by native ``CSVFile`` lines."""
    names: list[str] = []
    seen: dict[str, str] = {}
    for line in import_script.splitlines():
        match = CSV_FILE_RE.match(line)
        if not match:
            continue
        name = _csv_basename(match.group(1))
        prior = seen.get(name.casefold())
        if prior is not None and prior != name:
            raise RunnerError(f"CSV filenames collide on Windows: {prior!r} and {name!r}")
        if prior is None:
            seen[name.casefold()] = name
            names.append(name)
    if not names:
        raise RunnerError("Import section has no CSVFile source")
    return names


def rewrite_import_csv_paths(import_script: str) -> str:
    """Bind native ``CSVFile`` references to the bundle's plain basenames.

    The service deliberately rejects ``?scriptpath?`` paths.  Only that
    transport prefix is removed; source order, declarations, and CSV bytes are
    otherwise unchanged.
    """
    lines: list[str] = []
    for line in import_script.splitlines(keepends=True):
        if re.match(r"^\s*SaveAs:\s*", line, re.IGNORECASE):
            # The API owns the job-local RTD destination. Keep the original
            # RTS alongside the evidence directory for provenance.
            continue
        match = CSV_FILE_RE.match(line.rstrip("\r\n"))
        if not match:
            lines.append(line)
            continue
        name = _csv_basename(match.group(1))
        ending = line[len(line.rstrip("\r\n")):]
        prefix = line[:match.start(1)]
        lines.append(prefix + name + ending)
    return "".join(lines)


def _file_value(path: Path, compress: bool) -> str:
    """Bundle transport value: UTF-8 text, or base64 of one gzip member (service 0.5.2+)."""
    if not compress:
        return _read_text(path)
    data = path.read_bytes()
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RunnerError(f"fixture must be UTF-8 text: {path}") from exc
    return base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0)).decode("ascii")


def build_input_bundle(script_path: Path, *, compress: bool = False) -> tuple[str, str, dict[str, str]]:
    """Build ``(import_script, ordinary_script, files)`` from one fixture RTS."""
    if not script_path.is_file() or script_path.suffix.casefold() != ".rts":
        raise RunnerError(f"script must be an existing .rts file: {script_path}")
    text = _read_text(script_path)
    import_script, ordinary_script = split_import_section(text)
    names = referenced_csv_files(import_script)
    files: dict[str, str] = {}
    for name in names:
        path = script_path.parent / name
        if not path.is_file():
            raise RunnerError(f"Import CSVFile is missing beside script: {path}")
        files[name] = _file_value(path, compress)
    # DataValueFile tables travel as extra bundle files; the service binds
    # {{resource:<name>}} to the job-local copy.
    ordinary_lines: list[str] = []
    for line in ordinary_script.splitlines(keepends=True):
        match = re.match(r"^(\s*DataValueFile\s*:\s*)(.*?)(\s*(?://.*)?)(\r?\n)?$", line, re.IGNORECASE)
        if match and match.group(2).strip() and not match.group(2).strip().startswith("#"):
            name = _csv_basename(match.group(2))
            if name.casefold() not in {item.casefold() for item in files}:
                path = script_path.parent / name
                if not path.is_file():
                    raise RunnerError(f"DataValueFile is missing beside script: {path}")
                files[name] = _file_value(path, compress)
            line = f"{match.group(1)}{{{{resource:{name}}}}}{match.group(3)}{match.group(4) or ''}"
        ordinary_lines.append(line)
    return rewrite_import_csv_paths(import_script), "".join(ordinary_lines), files


def _settings_values(script: str, key: str) -> list[str]:
    values: list[str] = []
    in_settings = False
    for line in script.splitlines():
        section = SECTION_RE.match(line)
        if section and not line[:1].isspace():
            in_settings = section.group(1).strip().casefold() == "settings"
            continue
        if not in_settings:
            continue
        match = SETTING_RE.match(line)
        if match and match.group(1).casefold() == key.casefold():
            value = match.group(2).strip().strip('"').strip("'")
            if value not in values:
                values.append(value)
    return values


def _execution_bound(value: str, label: str) -> datetime:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2})?", value):
        raise RunnerError(f"{label} must be YYYY-MM-DD or YYYY-MM-DD HH:MM")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d" if len(value) == 10 else "%Y-%m-%d %H:%M")
    except ValueError as exc:
        raise RunnerError(f"invalid {label}: {value!r}") from exc
    if label == "end":
        if len(value) == 10:
            return datetime.combine(parsed.date(), clock_time.max)
        if parsed.hour == 0 and parsed.minute == 0:
            raise RunnerError("explicit execution end 00:00 is unsupported by native RealTest; choose the intended end explicitly")
    return parsed


def derive_job_settings(script: str, *, start: str | None = None,
                        end: str | None = None, barsize: str | None = None) -> dict[str, str]:
    """Resolve required API settings from explicit flags or one Settings block."""
    output: dict[str, str] = {}
    for key, supplied, label in (("StartDate", start, "start"),
                                 ("EndDate", end, "end"),
                                 ("BarSize", barsize, "barsize")):
        if supplied is not None:
            value = supplied.strip()
        else:
            values = _settings_values(script, key)
            if not values:
                raise RunnerError(f"{label} is missing; pass --{label} explicitly")
            if len(values) > 1:
                raise RunnerError(f"{label} is ambiguous in Settings; pass --{label} explicitly")
            value = values[0]
        if key in {"StartDate", "EndDate"}:
            _execution_bound(value, label)
        elif not value or "\n" in value or "\r" in value:
            raise RunnerError(f"{label} must be a non-empty single-line value")
        output[label] = value
    if _execution_bound(output["end"], "end") < _execution_bound(output["start"], "start"):
        raise RunnerError("end must be on or after start")
    return output


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(payload))


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunnerError(f"cannot read persisted {label}: {path}") from exc


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    value = deadline - time.monotonic()
    if value <= 0:
        raise DeadlineExceeded("overall client deadline expired; server job was left untouched")
    return value


CONNECTION_FILE = Path.home() / ".config" / "realtest-service" / "connection.json"


def saved_connection() -> dict[str, str]:
    """The saved service connection ({"url", "token"}), or {} when the file is absent."""
    try:
        return json.loads(CONNECTION_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


class RealTestAPI:
    def __init__(self, url: str | None = None, *, http_timeout: float = 30.0,
                 token: str | None = None):
        if http_timeout <= 0:
            raise ValueError("http_timeout must be positive")
        saved = saved_connection()
        url = url or os.environ.get("REALTEST_API_URL") or saved.get("url")
        if not url:
            raise ValueError(f"no RealTest API URL: pass --url, set REALTEST_API_URL or write {CONNECTION_FILE}")
        self.url = url.rstrip("/")
        self.http_timeout = float(http_timeout)
        token = token or os.environ.get("REALTEST_SERVICE_TOKEN") or saved.get("token")
        self.headers = {"Accept": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method: str, path: str, *, payload: Any = None,
                 query: Mapping[str, Any] | None = None,
                 headers_extra: Mapping[str, str] | None = None,
                 deadline: float | None = None) -> bytes:
        remaining = _remaining(deadline)
        timeout = self.http_timeout if remaining is None else min(self.http_timeout, remaining)
        url = self.url + (path if path.startswith("/") else "/" + path)
        if query:
            encoded = urlencode([(key, value) for key, value in query.items() if value is not None])
            if encoded:
                url += "?" + encoded
        body = None
        headers = dict(self.headers)
        if headers_extra:
            headers.update(headers_extra)
        if payload is not None:
            body = _json_bytes(payload)
            headers["Content-Type"] = "application/json"
        request = Request(url, data=body, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = str(exc)
            raise HTTPFailure(exc.code, detail, method, path) from exc
        except (URLError, socket.timeout, TimeoutError, OSError) as exc:
            raise RunnerError(f"HTTP {method} {path} failed: {exc}") from exc

    def json(self, method: str, path: str, *, payload: Any = None,
             query: Mapping[str, Any] | None = None,
             headers: Mapping[str, str] | None = None,
             deadline: float | None = None) -> Any:
        data = self._request(method, path, payload=payload, query=query,
                             headers_extra=headers, deadline=deadline)
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RunnerError(f"API returned non-JSON data for {method} {path}") from exc

    def bytes(self, path: str, *, deadline: float | None = None) -> bytes:
        return self._request("GET", path, deadline=deadline)

    def openapi(self, *, deadline: float | None = None) -> dict[str, Any]:
        value = self.json("GET", "/openapi.json", deadline=deadline)
        if not isinstance(value, dict):
            raise RunnerError("OpenAPI response is not an object")
        return value


def load_openapi(api: RealTestAPI, *, path: Path | None = None,
                 deadline: float | None = None) -> tuple[dict[str, Any], str]:
    """Load an explicitly supplied schema, otherwise the live service schema."""
    if path is not None and not path.is_file():
        raise RunnerError(f"OpenAPI schema does not exist: {path}")
    candidate = path
    if candidate is not None:
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunnerError(f"cannot read OpenAPI schema {candidate}: {exc}") from exc
        source = str(candidate)
    else:
        value = api.openapi(deadline=deadline)
        source = api.url + "/openapi.json"
    if not isinstance(value, dict) or not isinstance(value.get("paths"), dict):
        raise RunnerError(f"OpenAPI schema from {source} is missing paths")
    required = {"/jobs", "/jobs/{job_id}", "/jobs/{job_id}/request",
                "/jobs/{job_id}/artifacts/{name}", "/jobs/{job_id}/results/{kind}"}
    missing = sorted(required.difference(value["paths"]))
    if missing:
        raise RunnerError(f"OpenAPI schema from {source} lacks required paths: {', '.join(missing)}")
    return value, source


def _job_id(response: Any) -> str:
    if isinstance(response, Mapping):
        value = response.get("job_id", response.get("id"))
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise AmbiguousSubmission("POST /jobs returned no job id; reconcile by idempotency key before retrying")


def _submission_state(key: str, metadata: Mapping[str, Any], status: str,
                      **fields: Any) -> dict[str, Any]:
    state = {"idempotency_key": key, **dict(metadata), "status": status}
    state.update(fields)
    return state


def _submit_and_record(api: RealTestAPI, request: Mapping[str, Any], output: Path,
                       *, key: str, metadata: Mapping[str, Any], deadline: float,
                       unknown_message: str) -> str:
    try:
        response = api.json("POST", "/jobs", payload=request,
                            headers={"Idempotency-Key": key}, deadline=deadline)
    except (HTTPFailure, RunnerError) as exc:
        _write_json(output / "submission.json",
                    _submission_state(key, metadata, "ambiguous_or_rejected",
                                      error=str(exc)))
        if isinstance(exc, HTTPFailure):
            raise
        raise AmbiguousSubmission(unknown_message.format(error=exc)) from exc
    try:
        job_id = _job_id(response)
    except AmbiguousSubmission as exc:
        _write_json(output / "submission.json",
                    _submission_state(key, metadata, "ambiguous_or_rejected",
                                      response=response, error=str(exc)))
        raise
    _write_json(output / "job.json", {"job_id": job_id, "response": response})
    _write_json(output / "submission.json",
                _submission_state(key, metadata, "accepted", response=response))
    return job_id


def build_job_request(script_path: Path, *, start: str | None = None,
                      end: str | None = None, barsize: str | None = None,
                      mode: str = "test", account_size: float | None = None,
                      timeout: int = 120, name: str | None = None,
                      group: str | None = None, expected_engine_sha256: str | None = None,
                      allow_partial_data: bool = False, compress: bool = False) -> dict[str, Any]:
    import_script, ordinary_script, files = build_input_bundle(script_path, compress=compress)
    settings = derive_job_settings(ordinary_script, start=start, end=end, barsize=barsize)
    if timeout <= 0:
        raise RunnerError("timeout must be positive")
    request: dict[str, Any] = {
        "script": ordinary_script,
        "start": settings["start"],
        "end": settings["end"],
        "barsize": settings["barsize"],
        "mode": mode,
        "timeout": timeout,
        "input_bundle": {
            "files": files,
            "import_script": import_script,
            "time_basis": "native CSV timestamps as supplied; no client conversion",
        },
    }
    if compress:
        request["input_bundle"]["file_encoding"] = "gzip-base64"
    if account_size is not None:
        if account_size <= 0:
            raise RunnerError("account-size must be positive")
        request["account_size"] = account_size
    setting_account = _settings_values(ordinary_script, "AccountSize")
    if account_size is None and len(setting_account) == 1:
        try:
            request["account_size"] = float(setting_account[0])
        except ValueError as exc:
            raise RunnerError(f"AccountSize is not numeric: {setting_account[0]!r}") from exc
        if request["account_size"] <= 0:
            raise RunnerError("AccountSize must be positive")
    elif account_size is None and len(setting_account) > 1:
        raise RunnerError("AccountSize is ambiguous in Settings; pass --account-size explicitly")
    if expected_engine_sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_engine_sha256):
            raise RunnerError("expected engine SHA-256 must contain 64 hexadecimal characters")
        request["expected_engine_sha256"] = expected_engine_sha256
    if allow_partial_data:
        # The service refuses test dates outside the imported bars unless asked;
        # missing-bar and calendar probes need exactly that.
        request["allow_partial_data"] = True
    if name is not None:
        request["name"] = name
    if group is not None:
        request["group"] = group
    return request


def _result_pages(api: RealTestAPI, job_id: str, kind: str,
                  *, deadline: float | None) -> Any:
    rows: list[Any] = []
    offset = 0
    first: dict[str, Any] | None = None
    while True:
        payload = api.json("GET", f"/jobs/{quote(job_id, safe='')}/results/{kind}",
                           query={"format": "numeric", "limit": 1000, "offset": offset},
                           deadline=deadline)
        if not isinstance(payload, dict):
            return payload
        if first is None:
            first = dict(payload)
        page = payload.get("rows")
        if not isinstance(page, list):
            return payload
        rows.extend(page)
        total = payload.get("total")
        if not isinstance(total, int) or offset + len(page) >= total or not page:
            if first is None:
                return payload
            if offset == 0:
                return payload
            first["rows"] = rows
            first["total"] = len(rows) if isinstance(total, int) else total
            return first
        offset += len(page)


def _retrieve_results(api: RealTestAPI, job_id: str, result_dir: Path,
                      *, deadline: float | None, kinds=RESULT_KINDS) -> dict[str, str]:
    errors: dict[str, str] = {}
    for kind in kinds:
        try:
            payload = _result_pages(api, job_id, kind, deadline=deadline)
        except HTTPFailure as exc:
            errors[kind] = str(exc)
            continue
        except RunnerError as exc:
            errors[kind] = str(exc)
            continue
        _write_json(result_dir / f"{kind}.json", payload)
    return errors


def _retrieve_artifacts(api: RealTestAPI, job_id: str, status: Mapping[str, Any],
                        artifact_dir: Path, *, deadline: float | None) -> dict[str, str]:
    errors: dict[str, str] = {}
    artifact_dir.mkdir(parents=True, exist_ok=True)
    names = status.get("artifacts", [])
    if not isinstance(names, list):
        names = []
    for name in names:
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            errors[str(name)] = "invalid artifact name advertised by API"
            continue
        try:
            content = api.bytes(f"/jobs/{quote(job_id, safe='')}/artifacts/{quote(name, safe='')}",
                                deadline=deadline)
            (artifact_dir / name).write_bytes(content)
        except (HTTPFailure, RunnerError) as exc:
            errors[name] = str(exc)
    return errors


def poll_and_collect(api: RealTestAPI, job_id: str, output: Path, *,
                     deadline_seconds: float = 1800.0, poll_interval: float = 1.0,
                     result_kinds: tuple[str, ...] = RESULT_KINDS) -> dict[str, Any]:
    if deadline_seconds <= 0 or poll_interval <= 0:
        raise RunnerError("deadline-seconds and poll-interval must be positive")
    deadline = time.monotonic() + deadline_seconds
    output.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any]
    while True:
        status = dict(api.json("GET", f"/jobs/{quote(job_id, safe='')}", deadline=deadline))
        _write_json(output / "status.json", status)
        state = status.get("status")
        if state in TERMINAL_STATUSES:
            break
        remaining = _remaining(deadline)
        assert remaining is not None
        time.sleep(min(poll_interval, remaining))
    try:
        retrieved_request = api.json("GET", f"/jobs/{quote(job_id, safe='')}/request", deadline=deadline)
        _write_json(output / "request-retrieved.json", retrieved_request)
    except (HTTPFailure, RunnerError) as exc:
        _write_json(output / "request-retrieval-error.json", {"error": str(exc)})
    artifact_errors = _retrieve_artifacts(api, job_id, status, output / "artifacts", deadline=deadline)
    available = status.get("available_exports")
    kinds = tuple(kind for kind in result_kinds if available is None or kind in available)
    result_errors = _retrieve_results(api, job_id, output / "results", deadline=deadline, kinds=kinds)
    report = dict(status)
    report.update({"job_id": job_id, "artifact_errors": artifact_errors,
                   "result_errors": result_errors})
    manifest = status.get("manifest")
    if isinstance(manifest, Mapping):
        engine = manifest.get("engine")
        if engine is None and isinstance(manifest.get("files"), Mapping):
            engine = manifest["files"].get("engine")
        if engine is not None:
            report["native_engine"] = engine
    _write_json(output / "run.json", report)
    return report


def run_fixture(api: RealTestAPI, request: Mapping[str, Any], output: Path, *,
                openapi_path: Path | None = None, deadline_seconds: float = 1800.0,
                poll_interval: float = 1.0, idempotency_key: str | None = None,
                source_script: Path | None = None,
                result_kinds: tuple[str, ...] = RESULT_KINDS) -> dict[str, Any]:
    """Persist and submit one request, then collect its terminal job evidence."""
    if output.exists() and any(output.iterdir()):
        raise RunnerError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if deadline_seconds <= 0:
        raise RunnerError("deadline-seconds must be positive")
    deadline = time.monotonic() + deadline_seconds
    key = idempotency_key or str(uuid.uuid4())
    if source_script is not None:
        (output / "source.rts").write_bytes(source_script.read_bytes())
    _write_json(output / "request.json", dict(request))
    _write_json(output / "submission.json",
                _submission_state(key, {"url": api.url}, "persisted"))
    schema, schema_source = load_openapi(api, path=openapi_path, deadline=deadline)
    metadata = {"url": api.url, "openapi_source": schema_source,
                "api_version": schema.get("info", {}).get("version")}
    job_id = _submit_and_record(
        api, dict(request), output, key=key, metadata=metadata, deadline=deadline,
        unknown_message="POST /jobs outcome is unknown; no automatic retry: {error}",
    )
    return poll_and_collect(api, job_id, output, deadline_seconds=max(0.001, deadline - time.monotonic()),
                            poll_interval=poll_interval, result_kinds=result_kinds)


def retry_submission(api: RealTestAPI, output: Path, *,
                     deadline_seconds: float = 1800.0,
                     poll_interval: float = 1.0,
                     result_kinds: tuple[str, ...] = RESULT_KINDS) -> dict[str, Any]:
    """Retry one persisted submission with its exact request and key."""
    if not output.is_dir():
        raise RunnerError(f"retry output directory does not exist: {output}")
    request_path = output / "request.json"
    submission_path = output / "submission.json"
    if not request_path.is_file() or not submission_path.is_file():
        raise RunnerError("retry requires persisted request.json and submission.json")
    request = _read_json(request_path, "request.json")
    submission = _read_json(submission_path, "submission.json")
    if not isinstance(request, dict):
        raise RunnerError("persisted request.json must contain a JSON object")
    if not isinstance(submission, dict):
        raise RunnerError("persisted submission.json must contain a JSON object")
    key = submission.get("idempotency_key")
    if not isinstance(key, str) or not key.strip():
        raise RunnerError("persisted submission.json has no non-empty idempotency key")
    saved_url = submission.get("url")
    if not isinstance(saved_url, str) or not saved_url.strip():
        raise RunnerError("persisted submission.json has no saved API URL")
    if saved_url != api.url:
        raise RunnerError(f"retry API URL does not match persisted URL: {api.url} != {saved_url}")
    if deadline_seconds <= 0:
        raise RunnerError("deadline-seconds must be positive")
    deadline = time.monotonic() + deadline_seconds

    job_path = output / "job.json"
    if job_path.exists():
        if not job_path.is_file():
            raise RunnerError(f"persisted job.json is not a file: {job_path}")
        job = _read_json(job_path, "job.json")
        if not isinstance(job, dict):
            raise RunnerError("persisted job.json must contain a JSON object")
        job_id = job.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise RunnerError("persisted job.json has no non-empty job id")
    else:
        metadata = {"url": api.url, **{name: submission[name]
                                        for name in ("openapi_source", "api_version")
                                        if name in submission}}
        job_id = _submit_and_record(
            api, request, output, key=key, metadata=metadata, deadline=deadline,
            unknown_message="POST /jobs retry outcome is unknown: {error}",
        )
    return poll_and_collect(api, job_id, output,
                            deadline_seconds=max(0.001, deadline - time.monotonic()),
                            poll_interval=poll_interval, result_kinds=result_kinds)


def resume_job(api: RealTestAPI, job_id: str, output: Path, *,
               deadline_seconds: float = 1800.0, poll_interval: float = 1.0,
               result_kinds: tuple[str, ...] = RESULT_KINDS) -> dict[str, Any]:
    """Resume collection for a known server job without submitting anything."""
    if not job_id.strip():
        raise RunnerError("resume job id must be non-empty")
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "job.json", {"job_id": job_id, "resumed": True})
    return poll_and_collect(api, job_id, output, deadline_seconds=deadline_seconds,
                            poll_interval=poll_interval, result_kinds=result_kinds)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="RealTest API base URL (default: REALTEST_API_URL, else the saved "
                                      "~/.config/realtest-service/connection.json)")
    parser.add_argument("--output", type=Path, required=True, help="new or empty evidence directory")
    parser.add_argument("--script", type=Path, help="fixture .rts path; required unless --resume")
    parser.add_argument("--resume", metavar="JOB_ID", help="collect a saved job without submitting")
    parser.add_argument("--retry-submission", action="store_true",
                        help="retry a persisted submission using its saved request and key")
    parser.add_argument("--openapi", type=Path,
                        help="offline OpenAPI JSON; defaults to the live /openapi.json")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--barsize")
    parser.add_argument("--mode", default="test", choices=("test", "parse", "optimize", "test-scan"))
    parser.add_argument("--expected-engine-sha256")
    parser.add_argument("--allow-partial-data", action="store_true",
                        help="run although test dates extend beyond the imported bars")
    parser.add_argument("--account-size", type=float)
    parser.add_argument("--timeout", type=int, default=120, help="server execution timeout")
    parser.add_argument("--name")
    parser.add_argument("--group")
    parser.add_argument("--http-timeout", type=float, default=30.0)
    parser.add_argument("--deadline-seconds", type=float, default=1800.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--compress", action="store_true",
                        help="send bundle CSV files gzip+base64 encoded (service 0.5.2+)")
    parser.add_argument("--results", default=",".join(RESULT_KINDS),
                        help="paged numeric result kinds to fetch (comma list, or 'none'); "
                             "native CSV artifacts are always downloaded")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result_kinds = () if args.results.strip() == "none" else tuple(
            kind.strip() for kind in args.results.split(",") if kind.strip())
        if any(kind not in RESULT_KINDS for kind in result_kinds):
            raise RunnerError(f"--results accepts {', '.join(RESULT_KINDS)} or none")
        api = RealTestAPI(args.url, http_timeout=args.http_timeout)
        if args.retry_submission:
            if args.script is not None or args.resume is not None:
                raise RunnerError("--retry-submission conflicts with --script and --resume")
            report = retry_submission(api, args.output,
                                      deadline_seconds=args.deadline_seconds,
                                      poll_interval=args.poll_interval,
                                      result_kinds=result_kinds)
        elif args.resume:
            report = resume_job(api, args.resume, args.output,
                                deadline_seconds=args.deadline_seconds,
                                poll_interval=args.poll_interval,
                                result_kinds=result_kinds)
        else:
            if args.script is None:
                raise RunnerError("--script is required unless --resume is supplied")
            request = build_job_request(args.script, start=args.start, end=args.end,
                                        barsize=args.barsize, mode=args.mode,
                                        account_size=args.account_size, timeout=args.timeout,
                                        name=args.name, group=args.group,
                                        expected_engine_sha256=args.expected_engine_sha256,
                                        allow_partial_data=args.allow_partial_data,
                                        compress=args.compress)
            report = run_fixture(api, request, args.output, openapi_path=args.openapi,
                                 deadline_seconds=args.deadline_seconds,
                                 poll_interval=args.poll_interval,
                                 source_script=args.script, result_kinds=result_kinds)
        print(json.dumps({"job_id": report.get("job_id"), "status": report.get("status"),
                          "native_engine": report.get("native_engine"),
                          "artifact_errors": report.get("artifact_errors", {}),
                          "result_errors": report.get("result_errors", {})},
                         indent=2, sort_keys=True))
        return 0 if report.get("status") == "succeeded" else 2
    except (RunnerError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
