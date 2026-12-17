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
        def to_json(self):
            return "{}"

    monkeypatch.setattr("photontest.realtest_execution.run_rts", fake_run_rts)
    monkeypatch.setattr(worker_main, "_rts_result_model", lambda *args: ResultModel())
    monkeypatch.setattr(worker_main, "emit", lambda _event: None)

    worker_main.run_rts_workload(str(request_path), str(artifact))

    assert {key: seen[key] for key in expected} == expected
    assert set(seen).intersection({"include_pnl_attribution", "include_refused_entries"}) == set(expected)
