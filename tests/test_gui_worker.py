"""Tests for the canonical app-services worker protocol."""
import pytest
from photontest.app_services.worker.protocol import (
    ProgressEvent, LogEvent, ResultEvent, ErrorEvent,
    encode_event, decode_event
)


class TestWorkerProtocol:
    def test_encode_progress(self):
        event = ProgressEvent(phase="backtest", percent=50.0, message="Running")
        encoded = encode_event(event)
        assert '"type": "progress"' in encoded
        assert '"percent": 50.0' in encoded
    
    def test_decode_progress(self):
        event = ProgressEvent(phase="compile", percent=25.0, message="Compiling")
        encoded = encode_event(event)
        decoded = decode_event(encoded)
        assert isinstance(decoded, ProgressEvent)
        assert decoded.phase == "compile"
        assert decoded.percent == 25.0
    
    def test_encode_decode_log(self):
        event = LogEvent(level="warning", message="Test warning")
        decoded = decode_event(encode_event(event))
        assert isinstance(decoded, LogEvent)
        assert decoded.level == "warning"
    
    def test_encode_decode_result(self):
        event = ResultEvent(success=True, artifact_path="/tmp/result")
        decoded = decode_event(encode_event(event))
        assert isinstance(decoded, ResultEvent)
        assert decoded.success is True
    
    def test_encode_decode_error(self):
        event = ErrorEvent(message="Something failed", traceback="line 1\nline 2")
        decoded = decode_event(encode_event(event))
        assert isinstance(decoded, ErrorEvent)
        assert "failed" in decoded.message
    
    def test_decode_unknown_type(self):
        with pytest.raises(ValueError, match="Unknown event type"):
            decode_event('{"type": "unknown"}')



