from photontest_agent import tools


class _StubSession:
    def __init__(self):
        self.calls = []

    def start_run(self, *args, **kwargs):
        self.calls.append(("start_run", args, kwargs))
        return "runid123"

    def run_backtest_and_wait(self, *args, **kwargs):
        self.calls.append(("run_backtest_and_wait", args, kwargs))
        return {"status": "completed", "run_id": "runid123"}


def test_tools_start_run_passes_engine_options_and_benchmark(monkeypatch):
    stub = _StubSession()
    monkeypatch.setattr(tools, "_session", stub)
    rid = tools.start_run(
        portfolio_name="MomentumDemo",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-02-01",
        engine_options={"engine": "advanced_fast"},
        benchmark_source="yfinance:SPY",
    )
    assert rid == "runid123"
    method, args, kwargs = stub.calls[-1]
    assert method == "start_run"
    assert kwargs["engine_options"]["engine"] == "advanced_fast"
    assert kwargs["engine_options"]["benchmark_source"] == "yfinance:SPY"


def test_tools_run_backtest_and_wait_passes_engine_options_and_benchmark(monkeypatch):
    stub = _StubSession()
    monkeypatch.setattr(tools, "_session", stub)
    res = tools.run_backtest_and_wait(
        portfolio_name="MomentumDemo",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-02-01",
        engine_options={"allocator_mode": "fast"},
        benchmark_source="yfinance:SPY",
    )
    assert res["run_id"] == "runid123"
    method, args, kwargs = stub.calls[-1]
    assert method == "run_backtest_and_wait"
    assert kwargs["engine_options"]["allocator_mode"] == "fast"
    assert kwargs["engine_options"]["benchmark_source"] == "yfinance:SPY"
