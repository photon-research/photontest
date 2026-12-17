"""Tests for annotation and research journal functionality."""
import pytest
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from photontest.app_services.domain.annotations import (
    Annotation, AnnotationType, RunTag, ResearchSession, TRADE_TAGS
)
from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.domain.models import RunSpec


class TestAnnotationModel:
    def test_create_run_note(self):
        ann = Annotation.create_run_note("run123", "This is a test note")
        assert ann.annotation_type == AnnotationType.RUN_NOTE
        assert ann.run_id == "run123"
        assert ann.content == "This is a test note"
        assert ann.id is not None
    
    def test_create_run_tag(self):
        ann = Annotation.create_run_tag("run123", "experiment")
        assert ann.annotation_type == AnnotationType.TAG
        assert ann.content == "experiment"
    
    def test_create_trade_note(self):
        ann = Annotation.create_trade_note("run123", 5, "Interesting trade", "review")
        assert ann.annotation_type == AnnotationType.TRADE_NOTE
        assert ann.trade_idx == 5
        assert ann.metadata.get("tag") == "review"
    
    def test_create_period_note(self):
        ann = Annotation.create_period_note(
            "run123", "2023-01-01", "2023-03-31",
            "Q1 Market Crash", "#ff0000"
        )
        assert ann.annotation_type == AnnotationType.PERIOD_NOTE
        assert ann.start_date == "2023-01-01"
        assert ann.end_date == "2023-03-31"
        assert ann.color == "#ff0000"
    
    def test_serialization_roundtrip(self):
        ann = Annotation.create_run_note("run123", "Test note with **markdown**")
        json_str = ann.to_json()
        loaded = Annotation.from_json(json_str)
        assert loaded.id == ann.id
        assert loaded.content == ann.content
        assert loaded.annotation_type == ann.annotation_type


class TestResearchSession:
    def test_create_session(self):
        session = ResearchSession.create("Momentum Research", "Testing momentum strategies")
        assert session.name == "Momentum Research"
        assert session.id is not None
    
    def test_session_state(self):
        session = ResearchSession.create("Test Session")
        session.open_run_ids = ["run1", "run2"]
        session.selected_run_id = "run1"
        session.ui_state = {"active_tab": "overview"}
        
        json_str = session.to_json()
        loaded = ResearchSession.from_json(json_str)
        
        assert loaded.open_run_ids == ["run1", "run2"]
        assert loaded.selected_run_id == "run1"
        assert loaded.ui_state["active_tab"] == "overview"


class TestResultStoreAnnotations:
    @pytest.fixture
    def store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield ResultStore(Path(tmpdir))
    
    @pytest.fixture
    def run_id(self, store):
        spec = RunSpec(
            portfolio_name="TestPort",
            data_source="/path/to/data.csv",
            start_date="2020-01-01",
            end_date="2020-12-31",
        )
        record = store.create_run(spec)
        return record.run_id
    
    def test_add_and_get_run_note(self, store, run_id):
        ann = Annotation.create_run_note(run_id, "Test note")
        store.add_annotation(ann)
        
        notes = store.get_annotations(run_id, AnnotationType.RUN_NOTE)
        assert len(notes) == 1
        assert notes[0].content == "Test note"
    
    def test_add_and_get_tags(self, store, run_id):
        store.add_annotation(Annotation.create_run_tag(run_id, "experiment"))
        store.add_annotation(Annotation.create_run_tag(run_id, "promising"))
        
        tags = store.get_run_tags(run_id)
        assert len(tags) == 2
        assert "experiment" in tags
        assert "promising" in tags
    
    def test_add_trade_annotation(self, store, run_id):
        ann = Annotation.create_trade_note(run_id, 0, "Lucky trade", "lucky")
        store.add_annotation(ann)
        
        trade_anns = store.get_trade_annotations(run_id, trade_idx=0)
        assert len(trade_anns) == 1
        assert trade_anns[0].metadata["tag"] == "lucky"
    
    def test_delete_annotation(self, store, run_id):
        ann = Annotation.create_run_note(run_id, "To be deleted")
        store.add_annotation(ann)
        
        assert len(store.get_annotations(run_id)) == 1
        
        store.delete_annotation(ann.id)
        assert len(store.get_annotations(run_id)) == 0
    
    def test_update_annotation(self, store, run_id):
        ann = Annotation.create_run_note(run_id, "Original content")
        store.add_annotation(ann)
        
        ann.content = "Updated content"
        store.update_annotation(ann)
        
        notes = store.get_annotations(run_id, AnnotationType.RUN_NOTE)
        assert notes[0].content == "Updated content"
    
    def test_search_annotations(self, store, run_id):
        store.add_annotation(Annotation.create_run_note(run_id, "Alpha strategy notes"))
        store.add_annotation(Annotation.create_run_note(run_id, "Beta testing results"))
        
        results = store.search_annotations("alpha")
        assert len(results) == 1
        assert "Alpha" in results[0].content


class TestResultStoreResearchSessions:
    @pytest.fixture
    def store(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield ResultStore(Path(tmpdir))
    
    def test_save_and_get_session(self, store):
        session = ResearchSession.create("Test Session", "Description")
        session.open_run_ids = ["run1"]
        store.save_session(session)
        
        loaded = store.get_session(session.id)
        assert loaded is not None
        assert loaded.name == "Test Session"
        assert loaded.open_run_ids == ["run1"]
    
    def test_list_sessions(self, store):
        store.save_session(ResearchSession.create("Session 1"))
        store.save_session(ResearchSession.create("Session 2"))
        
        sessions = store.list_sessions()
        assert len(sessions) == 2
    
    def test_delete_session(self, store):
        session = ResearchSession.create("To Delete")
        store.save_session(session)
        
        assert store.get_session(session.id) is not None
        store.delete_session(session.id)
        assert store.get_session(session.id) is None


class TestTradeTagsConstant:
    def test_trade_tags_defined(self):
        assert len(TRADE_TAGS) >= 4
        assert "interesting" in TRADE_TAGS
        assert "review" in TRADE_TAGS


class TestRunTagEnum:
    def test_run_tag_values(self):
        assert RunTag.EXPERIMENT.value == "experiment"
        assert RunTag.PRODUCTION.value == "production"
        assert RunTag.PROMISING.value == "promising"
