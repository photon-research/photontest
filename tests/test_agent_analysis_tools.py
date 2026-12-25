"""The agent's analysis tools give real numbers: each test compares one answer with a figure worked out here."""
import json

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.models import ResultModel
from photontest_mcp.server import PhotonTestMCPServer, TOOL_DEFINITIONS

DATES = pd.bdate_range("2024-01-01", periods=200)  # row 0 is a Monday


@pytest.fixture
def server(tmp_path):
    return PhotonTestMCPServer(data_roots=(str(tmp_path),))


def _store(server, *, equity, trades=(), curves=None):
    result = ResultModel(
        run_id="r", portfolio_metrics={"Initial Capital": float(equity[0])}, strategy_metrics=[],
        equity_curves={"Combined": [float(v) for v in equity], **(curves or {})},
        equity_dates=[d.strftime("%Y-%m-%d") for d in DATES[:len(equity)]], drawdowns={}, trades=list(trades))
    return server.session.store_result(result, name="case", source_path="case.rts")


def _call(server, name, **args):
    response = server.handle_tool_call(name, args)
    assert response["success"], response
    return response["result"]


def _trade(row, pnl, **extra):
    return {"entry_date": row, "exit_date": row + 1, "symbol": "AAA", "pnl": pnl, "bars_held": 1} | extra


def test_trade_patterns_put_row_number_dates_on_their_weekday_and_month(server):
    # Rows 0, 5 and 10 are Mondays in January 2024; row 1 is a Tuesday; row 24 is Friday 2 February.
    trades = [_trade(0, 100.0), _trade(5, 50.0), _trade(10, -30.0), _trade(1, -80.0), _trade(24, 10.0),
              _trade(2, 9999.0, account_participating=False)]  # a tracker's trade is not account money
    run_id = _store(server, equity=np.full(200, 100_000.0), trades=trades)
    answer = _call(server, "analyze_trade_patterns", run_id=run_id)
    assert answer["total_trades"] == 5
    week, month = answer["time_patterns"]["day_of_week"], answer["time_patterns"]["month"]
    assert week["values"]["Monday"] == {"trades": 3, "win_rate": pytest.approx(2 / 3), "avg_pnl": pytest.approx(40.0),
                                        "total_pnl": pytest.approx(120.0)}
    assert (week["best"], week["worst"]) == ("Monday", "Tuesday")
    assert month["values"]["Jan"]["total_pnl"] == pytest.approx(40.0)
    assert month["values"]["Feb"]["trades"] == 1


def test_trade_patterns_report_a_broken_trade(server):
    run_id = _store(server, equity=np.full(200, 100_000.0), trades=[_trade(1, 10.0, entry_date="not a date")])
    response = server.handle_tool_call("analyze_trade_patterns", {"run_id": run_id})
    assert not response["success"] and "not a date" in response["error"]


def _regime_case(server, with_benchmark=True):
    # The market rises for 100 days, then falls. The account makes 10 a day in the rise and loses 5 a day in the fall.
    market = np.r_[100.0 * 1.01 ** np.arange(100), 100.0 * 1.01 ** 99 * 0.98 ** np.arange(1, 101)]
    equity = 100_000.0 + np.r_[10.0 * np.arange(100), 990.0 - 5.0 * np.arange(1, 101)]
    curves = {"Benchmark: SPY": [float(v) for v in market]} if with_benchmark else None
    return market, _store(server, equity=equity, curves=curves, trades=[_trade(60, 1.0), _trade(150, -1.0)])


def test_regime_analysis_reads_the_runs_benchmark_and_adds_up(server):
    _, run_id = _regime_case(server)
    answer = _call(server, "run_regime_analysis", run_id=run_id)
    assert answer["benchmark"] == "Benchmark: SPY"
    rows = {row["regime"]: row for row in answer["performance_by_regime"]}
    assert rows["bull"]["pnl"] > 0 > rows["bear"]["pnl"]
    assert rows["bull"]["trades"] == rows["bear"]["trades"] == 1
    # Every day from the first labelled one, the 51st, belongs to one regime, so the parts sum to the account's change.
    assert sum(row["pnl"] for row in rows.values()) == pytest.approx(100_490.0 - 100_490.0, abs=1e-6)
    assert "the day before" in answer["label_of_a_day"]


def test_regime_analysis_takes_a_benchmark_or_says_how_to_give_one(server, monkeypatch):
    market, run_id = _regime_case(server, with_benchmark=False)
    refused = server.handle_tool_call("run_regime_analysis", {"run_id": run_id})
    assert not refused["success"] and "benchmark='SPY'" in refused["error"]

    from photontest.app_services.adapters import photontest_adapter
    asked = []
    monkeypatch.setattr(photontest_adapter, "compute_benchmark_equity",
                        lambda source, dates, *_, **__: asked.append(source) or {"equity": list(market), "ticker": "SPY"})
    answer = _call(server, "run_regime_analysis", run_id=run_id, benchmark="SPY")
    assert asked == ["SPY"] and {row["regime"] for row in answer["performance_by_regime"]} >= {"bull", "bear"}

    monkeypatch.setattr(photontest_adapter, "compute_benchmark_equity",
                        lambda *_, **__: {"status": "unavailable", "ticker": "NOPE", "diagnostic": "no data returned"})
    failed = server.handle_tool_call("run_regime_analysis", {"run_id": run_id, "benchmark": "NOPE"})
    assert not failed["success"] and "no data returned" in failed["error"]


def test_monte_carlo_bootstrap_varies_the_end_value_and_shuffle_reports_only_drawdown(server):
    from photontest.research.monte_carlo import monte_carlo_returns

    returns = np.random.default_rng(1).normal(0.001, 0.01, 199)
    equity = 10_000.0 * np.cumprod(np.r_[1.0, 1.0 + returns])
    run_id = _store(server, equity=equity, trades=[_trade(1, -1000.0), _trade(2, 500.0), _trade(3, 1000.0)])
    answer = _call(server, "run_monte_carlo", run_id=run_id, n_simulations=300, seed=4)
    finals = 10_000.0 * (1.0 + np.array(monte_carlo_returns(returns, block_size=1, n_sims=300, seed=4).final_return_distribution))
    assert answer["pct_5"] == pytest.approx(np.percentile(finals, 5))
    assert answer["pct_95"] == pytest.approx(np.percentile(finals, 95))
    assert answer["pct_5"] < answer["median_final"] < answer["pct_95"]
    assert answer["original_final"] == pytest.approx(equity[-1])

    shuffled = _call(server, "run_monte_carlo", run_id=run_id, n_simulations=300, seed=4, method="shuffle")
    assert not {"median_final", "pct_5", "pct_95", "pct_profitable", "pct_beat_original"} & set(shuffled)
    # The worst order starts with the 1,000 loss, the best one takes it from a 11,500 peak.
    assert 100 * 1000 / 11_500 < shuffled["expected_max_dd"] < shuffled["max_dd_pct_95"] == pytest.approx(10.0)


def test_trade_contribution_works_on_a_finished_run(server):
    run_id = _store(server, equity=np.full(200, 100_000.0),
                    trades=[_trade(1, 700.0), _trade(2, 200.0), _trade(3, 200.0), _trade(4, -100.0)])
    answer = _call(server, "run_trade_contribution_analysis", run_id=run_id)
    assert answer["original_pnl"] == pytest.approx(1000.0)
    assert answer["pnl_without_top_1"] == pytest.approx(300.0)
    assert answer["top_trade_contribution"] == pytest.approx(70.0)
    neither = server.handle_tool_call("run_trade_contribution_analysis", {})
    assert not neither["success"] and "run_id" in neither["error"]


def test_describe_dataset_reads_a_saved_loader_frame(server, tmp_path):
    index = pd.MultiIndex.from_product([DATES[:30], ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.DataFrame(1.0, index=index, columns=list("OHLCV"))
    frame.to_parquet(tmp_path / "panel.parquet")
    answer = _call(server, "describe_dataset", path=str(tmp_path / "panel.parquet"))
    assert answer["symbols"] == ["AAA", "BBB"] and answer["symbol_count"] == 2
    assert answer["date_range"] == {"start": "2024-01-01", "end": "2024-02-09"}


def test_the_older_tool_names_are_not_listed_but_still_answer(server):
    names = {tool["name"] for tool in TOOL_DEFINITIONS}
    assert not names & {"run_walk_forward", "run_sensitivity_analysis"}
    assert "deprecated" not in json.dumps(TOOL_DEFINITIONS).lower()
    run_id = _store(server, equity=100_000.0 + np.arange(200), trades=[_trade(1, 700.0), _trade(2, 300.0)])
    assert _call(server, "run_walk_forward", run_id=run_id) == _call(server, "run_rolling_oos_test", run_id=run_id)
    assert _call(server, "run_sensitivity_analysis", run_id=run_id)["pnl_without_top_1"] == pytest.approx(300.0)


def test_a_target_sleeve_shows_its_fills_and_turnover_beside_the_trades(server):
    import photontest as pt
    from photontest.app_services.worker.worker_main import _rts_result_model

    index = pd.MultiIndex.from_product([DATES[:60], ["AAA"]], names=["date", "symbol"])
    close = np.where(np.arange(60) % 10 < 5, 100.0, 110.0)
    data = pd.DataFrame({"O": close, "H": close, "L": close, "C": close, "V": 1e6}, index=index)
    sleeve = pt.AdvancedStrategy(name="Sleeve", side="long", position_mode="target", entry_setup="", exit_rule="",
                                 qty_type="percent", quantity=0.5, quantity_expr="if(C > 105, 0.5, 0)")
    raw = pt.run_backtest(sleeve, data, options={"core": "rust_only"})
    run_id = server.session.store_result(_rts_result_model("r", "case.rts", [raw]), name="case", source_path="case.rts")
    fills = raw["target"]["external_fills"]
    for name, args in (("get_run_result_summary", {}), ("get_rts_run", {"part": "metrics"}),
                       ("get_rts_run", {"part": "trades"})):
        answer = _call(server, name, run_id=run_id, **args)
        assert answer["target_fill_count"] == len(fills) > 5, name
        assert answer["target_turnover"] == pytest.approx(raw["target"]["metrics"]["turnover"]), name
    plain = _store(server, equity=np.full(200, 100_000.0), trades=[_trade(1, 1.0)])
    assert "target_fill_count" not in _call(server, "get_run_result_summary", run_id=plain)


def test_monte_carlo_never_counts_a_deposit_as_a_gain(server, tmp_path):
    from photontest.realtest_execution import run_rts
    from photontest.app_services.worker.worker_main import _rts_result_model

    # A flat market: the account earns nothing, and a 50,000 deposit arrives on the first session of February.
    pd.DataFrame({"date": DATES[:60].strftime("%Y-%m-%d"), "symbol": "AAA", "open": 100.0, "high": 100.0, "low": 100.0,
                  "close": 100.0, "volume": 1e6}).to_csv(tmp_path / "bars.csv", index=False)
    script = tmp_path / "flat.rts"
    script.write_text("""Settings:
    DataFile: bars.csv
    AccountSize: 100000

Strategy: Flat
    Side: Long
    EntrySetup: C > 0
    ExitRule: BarsHeld >= 2
    Quantity: 10
    MaxPositions: 1
    CashInOut: If(Month <> Month[1], 50000, 0)
""")
    model = _rts_result_model("r", str(script), run_rts(script, engine_options={"core": "rust_only"}).results)
    assert model.equity_curves["Combined"][-1] > 140_000
    run_id = server.session.store_result(model, name="flat", source_path=str(script))
    answer = _call(server, "run_monte_carlo", run_id=run_id, n_simulations=50, seed=1)
    assert answer["pct_5"] == answer["pct_95"] == answer["original_final"] == pytest.approx(100_000.0)


def _with_deposit(equity: np.ndarray, bar: int, amount: float) -> tuple[np.ndarray, dict]:
    """The account's curve when ``amount`` arrives on ``bar``, and what a script run saves beside it."""
    curve = equity + amount * (np.arange(len(equity)) >= bar)
    return curve, {"realtest_compounded": True, "realtest_start_equity": float(equity[0]),
                   "realtest_period_profit": np.diff(equity, prepend=equity[0]).tolist(),
                   "realtest_period_allocation": np.r_[equity[0], curve[:-1]].tolist()}


def test_regimes_and_rolling_windows_never_count_a_deposit_as_profit(server):
    bars = np.arange(200)
    plain = 100_000.0 + 40.0 * bars + 300.0 * np.sin(bars / 3.0)
    prices = 100 + 20 * np.sin(bars / 25.0)
    funded, saved = _with_deposit(plain, 77, 50_000.0)
    answers = []
    for equity, accounting in ((plain, None), (funded, saved)):
        result = server.session.get_run_result(_store(server, equity=equity, trades=[_trade(1, 10.0)]))
        result.realtest_accounting, result.equity_curves["Benchmark: X"] = accounting, prices.tolist()
        server.session.get_run_result = lambda _, result=result: result
        answers.append([_call(server, "run_regime_analysis", run_id="r")["performance_by_regime"],
                        _call(server, "run_rolling_oos_test", run_id="r", n_windows=4)["windows"]])
        del server.session.get_run_result
    for (own_regimes, own_windows), (regimes, windows) in [answers]:
        assert [row["regime"] for row in regimes] == [row["regime"] for row in own_regimes]
        assert [row["pnl"] for row in regimes] == pytest.approx([row["pnl"] for row in own_regimes])
        assert len(windows) == len(own_windows) == 4
        assert max(row["max_dd"] for row in regimes) <= max(row["max_dd"] for row in own_regimes)
        assert max(row["return_pct"] for row in windows) < 5


def test_monte_carlo_says_so_when_deposits_cannot_be_left_out(server):
    run_id = _store(server, equity=100_000.0 + 50_000.0 * (np.arange(200) > 20), trades=[_trade(1, 10.0)])
    result = server.session.get_run_result(run_id)
    result.resolved_portfolio = {"canonical_json": json.dumps(
        {"strategies": [{"name": "T", "owner_cash_in_out": [["2024-01-30", 50_000]]}]})}
    server.session.get_run_result = lambda _: result
    refused = server.handle_tool_call("run_monte_carlo", {"run_id": run_id})
    assert not refused["success"] and "deposits or withdrawals" in refused["error"]
    assert _call(server, "run_monte_carlo", run_id=run_id, method="shuffle")["original_final"] == 100_010.0
