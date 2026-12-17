import pytest

from photontest_mcp.server import PhotonTestMCPServer


def test_mcp_preview_dataset_rows_are_capped(monkeypatch):
    server = PhotonTestMCPServer()
    seen = {}

    def fake_preview_dataset(path: str, rows: int = 10):
        seen["path"] = path
        seen["rows"] = rows
        return [{"ok": True}]

    monkeypatch.setattr(server.session, "preview_dataset", fake_preview_dataset)
    resp = server.handle_tool_call("preview_dataset", {"path": "x.csv", "rows": 999999})
    assert resp["success"] is True
    assert resp["result"] == [{"ok": True}]
    assert seen["rows"] == 200


def test_mcp_get_run_logs_returns_tail(monkeypatch):
    server = PhotonTestMCPServer()
    monkeypatch.setattr(server.session, "get_run_logs", lambda run_id, limit=500: [f"l{i}" for i in range(10)])
    resp = server.handle_tool_call("get_run_logs", {"run_id": "r1", "limit": 3})
    assert resp["success"] is True
    assert resp["result"] == ["l7", "l8", "l9"]


def test_mcp_get_run_result_truncates_large_payloads(monkeypatch):
    server = PhotonTestMCPServer()

    class DummyResult:
        run_id = "r1"
        portfolio_metrics = {"Sharpe": 1.0, "CAGR": 0.2}
        trades = [{"pnl": 1.0}] * 6000
        equity_dates = list(range(10))
        equity_curves = {"Combined": list(range(10))}
        drawdowns = {"Combined": [0.0] * 10}

        def to_dict(self):
            raise AssertionError("to_dict should not be called for oversized results")

    monkeypatch.setattr(server.session, "get_run_result", lambda run_id: DummyResult())
    resp = server.handle_tool_call("get_run_result", {"run_id": "r1"})
    assert resp["success"] is True
    assert resp["result"]["truncated"] is True
    assert resp["result"]["n_trades"] == 6000


def test_trade_pages_return_an_explicit_continuation(monkeypatch):
    server = PhotonTestMCPServer()
    result = type("Result", (), {
        "run_id": "r1", "trades": [{"id": i} for i in range(5)],
    })()
    monkeypatch.setattr(server.session, "get_run_result", lambda run_id: result)

    first = server.handle_tool_call("get_run_trades", {"run_id": "r1", "limit": 2})["result"]
    second = server.handle_tool_call(
        "get_run_trades", {"run_id": "r1", "offset": first["next_offset"], "limit": 2},
    )["result"]
    assert first["has_more"] is True and first["next_offset"] == 2
    assert [row["id"] for row in second["trades"]] == [2, 3]


def test_equity_can_be_downsampled_without_losing_endpoints(monkeypatch):
    server = PhotonTestMCPServer()
    result = type("Result", (), {
        "run_id": "r1",
        "equity_dates": [f"d{i}" for i in range(10)],
        "equity_curves": {"Combined": [float(i) for i in range(10)]},
    })()
    monkeypatch.setattr(server.session, "get_run_result", lambda run_id: result)
    page = server.handle_tool_call(
        "get_run_equity_series", {"run_id": "r1", "max_points": 4},
    )["result"]
    assert page["sampling"] == "uniform_index_endpoints"
    assert page["dates"][0] == "d0" and page["dates"][-1] == "d9"
    assert len(page["equity"]) == 4


def test_two_run_comparison_is_concise_and_direction_neutral(monkeypatch):
    server = PhotonTestMCPServer(permissions="read_only")
    results = {
        "a": type("Result", (), {"run_id": "a", "portfolio_metrics": {"Sharpe": 1.0}})(),
        "b": type("Result", (), {"run_id": "b", "portfolio_metrics": {"Sharpe": 1.4}})(),
    }
    monkeypatch.setattr(server.session, "get_run_result", lambda run_id: results.get(run_id))
    response = server.handle_tool_call(
        "compare_runs", {"run_id_a": "a", "run_id_b": "b", "metrics": ["Sharpe"]},
    )
    assert response["success"] is True
    assert response["result"]["metrics"] == [
        {"metric": "Sharpe", "a": 1.0, "b": 1.4, "delta_b_minus_a": pytest.approx(0.4)},
    ]
    assert response["result"]["limitations"]
