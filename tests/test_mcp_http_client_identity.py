from __future__ import annotations

import json

import pytest

from photontest_mcp.http_client import PhotonTestMCPHTTPClient
from photontest_mcp.identity import MCPIdentityMismatch


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def _capabilities(**overrides):
    result = {
        "product": "photontest-mcp",
        "package_version": "999.0-diagnostic-only",
        "protocol_major": 1,
        "transport": "http",
    }
    result.update(overrides)
    return {"success": True, "result": result}


def test_http_client_checks_identity_before_first_tool_call(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        requests.append(payload)
        if payload["params"]["name"] == "get_capabilities":
            return _Response(_capabilities())
        return _Response({"success": True, "result": []})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = PhotonTestMCPHTTPClient("http://127.0.0.1:8766", token="test")

    assert client.call_tool("list_datasets")["success"] is True
    assert [request["params"]["name"] for request in requests] == [
        "get_capabilities",
        "list_datasets",
    ]


@pytest.mark.parametrize(
    "capabilities",
    [
        {},
        {"product": "some-other-service", "protocol_major": 1},
        {"product": "photontest-mcp", "protocol_major": 2},
    ],
)
def test_http_client_rejects_wrong_service_before_tool_call(monkeypatch, capabilities):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return _Response({"success": True, "result": capabilities})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = PhotonTestMCPHTTPClient("http://127.0.0.1:8766")

    with pytest.raises(MCPIdentityMismatch, match="mismatch"):
        client.call_tool("list_datasets")
    assert len(requests) == 1
