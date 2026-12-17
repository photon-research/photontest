"""Annotation models for research journal functionality."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional
import json
import uuid


class AnnotationType(Enum):
    """Type of annotation."""
    RUN_NOTE = "run_note"           # General note on a run
    TRADE_NOTE = "trade_note"       # Note on a specific trade
    PERIOD_NOTE = "period_note"     # Note on a date range
    TAG = "tag"                     # Tag/category


class RunTag(Enum):
    """Predefined run tags."""
    EXPERIMENT = "experiment"
    PRODUCTION = "production"
    FAILED = "failed"
    PROMISING = "promising"
    BASELINE = "baseline"
    ARCHIVED = "archived"


# Predefined trade tags
TRADE_TAGS = ["interesting", "bug", "review", "lucky", "unlucky", "regime_change"]


@dataclass
class Annotation:
    """Base annotation model."""
    id: str
    annotation_type: AnnotationType
    run_id: str
    content: str  # Markdown content for notes, tag name for tags
    created_at: datetime
    updated_at: datetime
    
    # Optional fields depending on type
    trade_idx: Optional[int] = None           # For trade annotations
    start_date: Optional[str] = None          # For period annotations (YYYY-MM-DD)
    end_date: Optional[str] = None            # For period annotations
    color: Optional[str] = None               # For period annotations (hex color)
    metadata: dict = field(default_factory=dict)  # Flexible metadata
    
    @classmethod
    def create_run_note(cls, run_id: str, content: str) -> Annotation:
        """Create a run note annotation."""
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid.uuid4())[:12],
            annotation_type=AnnotationType.RUN_NOTE,
            run_id=run_id,
            content=content,
            created_at=now,
            updated_at=now,
        )
    
    @classmethod
    def create_run_tag(cls, run_id: str, tag: str) -> Annotation:
        """Create a run tag annotation."""
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid.uuid4())[:12],
            annotation_type=AnnotationType.TAG,
            run_id=run_id,
            content=tag,
            created_at=now,
            updated_at=now,
        )
    
    @classmethod
    def create_trade_note(cls, run_id: str, trade_idx: int, content: str, tag: Optional[str] = None) -> Annotation:
        """Create a trade annotation."""
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid.uuid4())[:12],
            annotation_type=AnnotationType.TRADE_NOTE,
            run_id=run_id,
            content=content,
            trade_idx=trade_idx,
            created_at=now,
            updated_at=now,
            metadata={"tag": tag} if tag else {},
        )
    
    @classmethod
    def create_period_note(cls, run_id: str, start_date: str, end_date: str, 
                          content: str, color: str = "#90caf9") -> Annotation:
        """Create a period annotation for equity chart."""
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid.uuid4())[:12],
            annotation_type=AnnotationType.PERIOD_NOTE,
            run_id=run_id,
            content=content,
            start_date=start_date,
            end_date=end_date,
            color=color,
            created_at=now,
            updated_at=now,
        )
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["annotation_type"] = self.annotation_type.value
        d["created_at"] = self.created_at.isoformat()
        d["updated_at"] = self.updated_at.isoformat()
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> Annotation:
        d = d.copy()
        d["annotation_type"] = AnnotationType(d["annotation_type"])
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        d["updated_at"] = datetime.fromisoformat(d["updated_at"])
        if d.get("metadata") and isinstance(d["metadata"], str):
            d["metadata"] = json.loads(d["metadata"])
        return cls(**d)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)
    
    @classmethod
    def from_json(cls, s: str) -> Annotation:
        return cls.from_dict(json.loads(s))


@dataclass
class ResearchSession:
    """Saved research session state."""
    id: str
    name: str
    description: str
    created_at: datetime
    updated_at: datetime
    
    # Session state
    open_run_ids: list[str] = field(default_factory=list)
    selected_run_id: Optional[str] = None
    active_comparisons: list[str] = field(default_factory=list)
    ui_state: dict = field(default_factory=dict)  # Tab positions, filters, etc.
    
    @classmethod
    def create(cls, name: str, description: str = "") -> ResearchSession:
        now = datetime.now(timezone.utc)
        return cls(
            id=str(uuid.uuid4())[:12],
            name=name,
            description=description,
            created_at=now,
            updated_at=now,
        )
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "open_run_ids": self.open_run_ids,
            "selected_run_id": self.selected_run_id,
            "active_comparisons": self.active_comparisons,
            "ui_state": self.ui_state,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> ResearchSession:
        d = d.copy()
        d["created_at"] = datetime.fromisoformat(d["created_at"])
        d["updated_at"] = datetime.fromisoformat(d["updated_at"])
        return cls(**d)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_json(cls, s: str) -> ResearchSession:
        return cls.from_dict(json.loads(s))
