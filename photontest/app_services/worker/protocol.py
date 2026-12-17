"""IPC protocol for worker <-> GUI communication."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Literal, Optional, Union
import json

@dataclass
class ProgressEvent:
    type: Literal["progress"] = "progress"
    phase: str = ""
    percent: float = 0.0
    message: str = ""

@dataclass
class LogEvent:
    type: Literal["log"] = "log"
    level: str = "info"  # info, warning, error
    message: str = ""

@dataclass
class ResultEvent:
    type: Literal["result"] = "result"
    success: bool = True
    artifact_path: str = ""

@dataclass
class ErrorEvent:
    type: Literal["error"] = "error"
    message: str = ""
    traceback: str = ""

WorkerEvent = Union[ProgressEvent, LogEvent, ResultEvent, ErrorEvent]

def encode_event(event: WorkerEvent) -> str:
    return json.dumps(asdict(event))

def decode_event(line: str) -> WorkerEvent:
    d = json.loads(line)
    t = d.get("type")
    if t == "progress":
        return ProgressEvent(**d)
    elif t == "log":
        return LogEvent(**d)
    elif t == "result":
        return ResultEvent(**d)
    elif t == "error":
        return ErrorEvent(**d)
    raise ValueError(f"Unknown event type: {t}")
