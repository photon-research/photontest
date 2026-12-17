from photontest.app_services.worker import worker_main
from photontest.app_services.worker.protocol import LogEvent

class _BadFile:
    def write(self, s: str) -> int:
        raise OSError("disk full")
    def flush(self) -> None:
        raise OSError("disk full")

def test_emit_disables_event_log_on_write_failure(monkeypatch):
    worker_main._event_log_file = _BadFile()
    worker_main.emit(LogEvent(level="info", message="hello"))
    assert worker_main._event_log_file is None
