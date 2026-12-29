import json
from types import SimpleNamespace

import pytest

from photontest.app_services.worker import worker_main


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {}),
        ({"include_pnl_attribution": True, "include_refused_entries": False},
         {"include_pnl_attribution": True, "include_refused_entries": False}),
    ],
)
def test_rts_worker_forwards_optional_diagnostic_flags(tmp_path, monkeypatch, options, expected):
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps({
        "kind": "rts_test", "origin_path": "/tmp/source.rts", "source_text": "",
        **options,
    }))
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    seen = {}

    def fake_run_rts(*args, **kwargs):
        seen.update(kwargs)
        from photontest.realtest_execution import RTSRunResult
        return RTSRunResult(mode='test', results=[], tables={}, data_used={}, artifact_paths={})

    class ResultModel:
        after_tax = currency = None

        def to_json(self):
            return "{}"

    monkeypatch.setattr("photontest.realtest_execution.run_rts", fake_run_rts)
    monkeypatch.setattr(worker_main, "_rts_result_model", lambda *args: ResultModel())
    monkeypatch.setattr(worker_main, "emit", lambda _event: None)

    worker_main.run_rts_workload(str(request_path), str(artifact))

    assert {key: seen[key] for key in expected} == expected
    assert set(seen).intersection({"include_pnl_attribution", "include_refused_entries"}) == set(expected)


def test_the_app_hears_of_a_fall_back_before_the_slow_run_starts(tmp_path, monkeypatch):
    import warnings

    request = tmp_path / "request.json"
    request.write_text(json.dumps({"kind": "rts_scan", "origin_path": "/tmp/source.rts", "source_text": ""}))
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    events, heard = [], []

    def fake_run_rts(*args, **kwargs):
        from photontest.engine.rust.dispatch import CoreFallbackWarning
        from photontest.realtest_execution import RTSRunResult
        for _ in range(2):
            warnings.warn("This run uses the slower Python engine: a reason.", CoreFallbackWarning)
        heard.extend(event.message for event in events if getattr(event, "level", "") == "warning")
        assert events[-1].type == "progress" and events[-1].message == heard[0]  # the line beside the running clock says it
        return RTSRunResult(mode="scan", results=[], tables={}, data_used={}, artifact_paths={})

    monkeypatch.setattr("photontest.realtest_execution.run_rts", fake_run_rts)
    monkeypatch.setattr(worker_main, "emit", events.append)
    worker_main.run_rts_workload(str(request), str(artifact))

    assert heard == ["This run uses the slower Python engine: a reason."]
    assert json.loads((artifact / "rts.json").read_text())["warnings"] == heard
