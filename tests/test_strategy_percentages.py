"""Each strategy's percentages use the money it sizes its trades from, so its neighbours do not change them."""
from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.app_services.worker.worker_main import _rts_result_model
from photontest.cli_results import build_report
from photontest.metrics.portfolio_metrics import PortfolioMetrics

pytestmark = pytest.mark.skipif(find_spec("photon_rust_core") is None, reason="needs the Rust core")
RUST = {"core": "rust_only"}
CAPITAL = 100_000.0


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(3)
    frames = []
    for symbol in ("AAA", "BBB", "CCC"):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
        frames.append(pd.DataFrame({"O": close, "H": close * 1.004, "L": close * 0.996, "C": close, "V": 1e6},
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategy(name, setup="C > MA(C, 10)", exit_rule="C < MA(C, 10)", **fields):
    return pt.AdvancedStrategy(**{"name": name, "side": "long", "entry_setup": setup, "exit_rule": exit_rule,
                                  "max_positions": 3, "qty_type": "percent", "quantity": 0.1, **fields})


def _run(panel, *strategies, core="rust_only", **options):
    options = {**(RUST if core == "rust_only" else {"core": "python", "bar_core": "off"}), **options}
    result = pt.run_backtest(list(strategies), panel, initial_capital=CAPITAL, options=options)
    return {row["strategy_name"]: row for row in (result if isinstance(result, list) else [result])}


def _same(stats, alone, keys=("ROR", "MaxDD", "Sharpe", "AvgExp", "MaxExp")):
    for key in keys:
        assert stats[key] == pytest.approx(alone[key], rel=0.06, abs=1e-3), key


OTHERS = (("Dip", "C < MA(C, 5)", "C > MA(C, 5)"), ("Slow", "C > MA(C, 60)", "C < MA(C, 60)"))


@pytest.mark.parametrize("core", ["rust_only", "python"])
def test_python_percentages_do_not_depend_on_the_neighbours(panel, core):
    alone = pt.calculate_metrics(_run(panel, _strategy("Trend"), core=core)["Trend"])
    for count in (1, 2):
        rows = _run(panel, _strategy("Trend"), *(_strategy(*other) for other in OTHERS[:count]), core=core)
        row = rows["Trend"]
        stats = pt.calculate_metrics(row)
        _same(stats, alone)
        # the dollars stay the strategy's own
        assert stats["NetProfit"] == pytest.approx(row["final_equity"] - row["initial_capital"])
        assert row["initial_capital"] == pytest.approx(CAPITAL / (count + 1))
        assert np.isnan(stats["MAE"]) and np.isnan(alone["MAE"])  # this run did not record best and worst points


def test_the_curve_is_the_profit_over_the_account_that_morning(panel):
    rows = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0]))
    row, account = rows["Trend"], np.asarray(rows["PORTFOLIO"]["equity_curve"])
    profit = np.diff(row["equity_curve_alloc_net"], prepend=row["initial_capital"])
    expected = CAPITAL * np.cumprod(1 + profit / np.r_[CAPITAL, account[:-1]])
    assert row["percent_base"] == "account" and row["percent_start"] == CAPITAL
    assert np.allclose(row["equity_curve_percent"], expected)
    assert "equity_curve_percent" not in rows["PORTFOLIO"]


def test_a_declared_allocation_that_sizes_from_the_account_is_measured_on_it(panel):
    alone = pt.calculate_metrics(_run(panel, _strategy("Trend"))["Trend"])
    rows = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0], allocation=0.5))
    _same(pt.calculate_metrics(rows["Trend"]), alone)
    assert rows["Dip"]["percent_base"] == "account"  # it buys for a tenth of the account, whatever it declares
    _same(pt.calculate_metrics(rows["Dip"]), pt.calculate_metrics(_run(panel, _strategy(*OTHERS[0]))["Dip"]))
    apart = _run(panel, _strategy("Trend", allocation=0.5), _strategy(*OTHERS[0], allocation=0.5), use_combined_equity=False)
    assert apart["Dip"]["percent_base"] == "allocation"


@pytest.mark.parametrize("basis, scale", [("combined", 0.5), ("own", 1.0), ("start", 0.5)])
def test_an_allocation_basis_is_the_base(panel, basis, scale):
    rows = _run(panel, _strategy("Trend", allocation_basis=basis, allocation_scale=scale), _strategy(*OTHERS[0]))
    row, account = rows["Trend"], np.asarray(rows["PORTFOLIO"]["equity_curve"])
    net = np.asarray(row["equity_curve_alloc_net"])
    profit = np.diff(net, prepend=row["initial_capital"])
    # the account, the strategy's own equity counted from the account's start, or that fixed start
    now = {"combined": account, "own": net - row["initial_capital"] + CAPITAL, "start": np.full(len(net), CAPITAL)}[basis]
    money = scale * np.r_[CAPITAL, now[:-1]]
    grown = money[0] * np.cumprod(1 + profit / money)
    assert row["percent_base"] == "allocation" and row["percent_start"] == pytest.approx(scale * CAPITAL)
    assert np.allclose(row["equity_curve_percent"], grown)


@pytest.mark.parametrize("core", ["rust_only", "python"])
@pytest.mark.parametrize("shared_cash, base", [(False, "allocation"), ("false", "allocation"), ("true", "account")])
def test_separate_cash_keeps_its_own_sleeve(panel, core, shared_cash, base):
    row = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0]), core=core, shared_cash=shared_cash)["Trend"]
    assert row["percent_base"] == base and ("equity_curve_percent" in row) == (base == "account")


def test_a_tracker_uses_its_own_capital(panel):
    rows = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0]), _strategy("Copy", is_tracker=True))
    alone = pt.calculate_metrics(_run(panel, _strategy("Trend"))["Trend"])
    assert rows["Copy"]["percent_base"] == "allocation"
    _same(pt.calculate_metrics(rows["Copy"]), alone)


def test_a_tracker_with_a_fixed_start_uses_that_start(panel):
    fixed = {"allocation_basis": "start"}
    rows = _run(panel, _strategy("Trend", **fixed), _strategy(*OTHERS[0]), _strategy("Copy", is_tracker=True, **fixed))
    assert rows["Copy"]["percent_start"] == CAPITAL  # it sizes from the account's start, like the strategy it copies
    _same(pt.calculate_metrics(rows["Copy"]), pt.calculate_metrics(rows["Trend"]))


def test_diversification_ratio_is_the_volatility_sum_over_the_book(panel):
    rows = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0]))
    book = rows.pop("PORTFOLIO")
    metrics = PortfolioMetrics(list(rows.values()), portfolio_result=book).calculate_all()
    vols = [np.std(pt.MetricsCalculator(row).returns, ddof=1) for row in rows.values()]
    expected = sum(vols) / np.std(pt.MetricsCalculator(book).returns, ddof=1)
    assert metrics["DiversificationRatio"] == pytest.approx(expected)


SCRIPT = """Settings:
    StartDate: 2020-01-01
    EndDate: Latest
    AccountSize: 100000
Template: Base
    Side: Long
    QtyType: Percent
    Quantity: 10
    MaxPositions: 3
Strategy: Trend
    Using: Base
    EntrySetup: C > MA(C, 10)
    ExitRule: C < MA(C, 10)
"""
DIP = """Strategy: Dip
    Using: Base
    EntrySetup: C < MA(C, 5)
    ExitRule: C > MA(C, 5)
"""
SLOW = DIP.replace("Dip", "Slow").replace("C < MA(C, 5)", "C > MA(C, 60)").replace("C > MA(C, 5)", "C < MA(C, 60)")
COPY = SCRIPT[SCRIPT.index("Strategy: Trend"):].replace("Trend", "Copy") + "    Tracker: True\n"


def _script(panel, folder, text):
    from photontest.realtest_execution import run_rts

    panel.reset_index().to_csv(folder / "bars.csv", index=False)
    raw = run_rts("book.rts", mode="test", source_text=text, data=str(folder / "bars.csv"), engine_options=RUST).results
    cli = {line["result"]: line for line in build_report(raw)["strategies"]}
    app = {row["name"]: row for row in _rts_result_model("run", "book.rts", raw).strategy_metrics}
    return cli, app


@pytest.mark.parametrize("extra", ["", DIP, DIP + SLOW, DIP + "StatsGroup: Pair\n    Using: Trend, Dip\n"])
def test_script_run_reads_the_same_on_the_command_line_and_in_the_app(panel, tmp_path, extra):
    base_cli, base_app = _script(panel, tmp_path, SCRIPT + COPY)
    cli, app = _script(panel, tmp_path, SCRIPT + extra + COPY)
    assert [name for name, row in app.items() if row.get("is_tracker")] == ["Copy"]
    for name in ("Trend", "Copy"):  # Copy is a tracker of the same rules
        for key in ("annual_return_pct", "max_drawdown_pct", "sharpe"):
            assert cli[name][key] == pytest.approx(base_cli[name][key], rel=0.06), (name, key)
        assert app[name]["CAGR"] * 100 == pytest.approx(cli[name]["annual_return_pct"])
        assert app[name]["MaxDD"] == pytest.approx(cli[name]["max_drawdown_pct"])
        assert app[name]["Sharpe"] == pytest.approx(cli[name]["sharpe"])
        assert app[name]["TotalReturnPct"] == pytest.approx(base_app[name]["TotalReturnPct"], rel=0.06)
        assert app[name]["AvgExposure"] == pytest.approx(base_app[name]["AvgExposure"], rel=0.06)


def test_an_agent_counts_the_account_s_trades_without_a_tracker_s(panel, tmp_path):
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest.app_services.services.reporting import _stored_results
    from photontest_mcp.server import PhotonTestMCPServer

    panel.reset_index().to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "book.rts").write_text(SCRIPT.replace("Settings:\n", "Settings:\n    DataFile: bars.csv\n") + COPY)
    server = PhotonTestMCPServer()
    server.session._data_catalog = DataCatalog([str(tmp_path)])

    def call(name, **args):
        answer = server.handle_tool_call(name, args)
        assert answer["success"], answer
        return answer["result"]

    run = call("run_rts_script", path=str(tmp_path / "book.rts"), engine_options=RUST)
    count, stored = run["metrics"]["Trades"], server.session.get_run_result(run["run_id"])
    assert len(stored.trades) > count > 0  # the list keeps the tracker's trades, each marked
    assert run["n_trades"] == call("get_run_result_summary", run_id=run["run_id"])["n_trades"] == count
    report = build_report(_stored_results(stored))
    assert report["book"]["trades"] == count
    assert {row["result"]: row["role"] for row in report["strategies"]} == {"Trend": "strategy", "Copy": "tracker"}


def test_start_percent_keeps_its_own_sleeve(panel, tmp_path):
    half = "    StartPercent: 50\n"
    _, app = _script(panel, tmp_path, SCRIPT + half + DIP + half)
    row = app["Trend"]
    assert row["TotalReturnPct"] == pytest.approx(row["NetProfit"] / 50_000 * 100)


@pytest.mark.parametrize("line, base", [("", "account"), ("    Allocation: S.Equity\n", "account"),
                                        ("    Allocation: S.Equity / 2\n", "allocation")])
def test_a_script_with_one_strategy_says_what_it_sizes_from(panel, tmp_path, line, base):
    from photontest.realtest_execution import run_rts

    panel.reset_index().to_csv(tmp_path / "bars.csv", index=False)
    row = run_rts("book.rts", mode="test", source_text=SCRIPT + line, data=str(tmp_path / "bars.csv"),
                  engine_options=RUST).results[0]
    assert row["percent_base"] == base and row["initial_capital"] == CAPITAL


def test_a_weight_book_uses_the_part_of_the_account_it_sizes_from(panel):
    """The engine sizes a target strategy from the account times its allocation, not from its own sleeve's balance."""
    weights = {"position_mode": "target", "quantity_expr": "0.3", "entry_setup": "", "exit_rule": "", "allocation": 0.5}
    rows = _run(panel, _strategy("Half", **weights), _strategy("Dip", **{**weights, "quantity_expr": "0.1"}))
    row, account = rows["Half"], np.asarray(rows["PORTFOLIO"]["equity_curve"])
    profit = np.diff(row["equity_curve_alloc_net"], prepend=row["initial_capital"])
    assert row["percent_base"] == "allocation" and row["percent_start"] == CAPITAL / 2
    assert np.allclose(row["equity_curve_percent"],
                       CAPITAL / 2 * np.cumprod(1 + profit / (0.5 * np.r_[CAPITAL, account[:-1]])))


def test_a_leverage_factor_is_not_a_bigger_account(panel):
    """The return on the account really doubles, and it reads the same alone and beside another strategy."""
    factor = {"capital_factor": 2.0, "allow_negative_free_cash": True}
    plain = pt.calculate_metrics(_run(panel, _strategy("Trend"))["Trend"])
    alone = pt.calculate_metrics(_run(panel, _strategy("Trend"), **factor)["Trend"])
    row = _run(panel, _strategy("Trend"), _strategy(*OTHERS[0]), **factor)["Trend"]
    assert row["percent_base"] == "account" and row["percent_start"] == CAPITAL
    _same(pt.calculate_metrics(row), alone)
    assert alone["AvgExp"] == pytest.approx(2 * plain["AvgExp"], rel=0.06)


def _rows(net, script=None, **fields):
    """The engine's rows for strategies with these net curves on a 100,000 account."""
    from photontest.engine.results import ResultInputs, build_results_from_inputs

    net = np.asarray(net, dtype=float)
    names = [f"S{i}" for i in range(net.shape[1])]
    return build_results_from_inputs(ResultInputs(**{
        "strategies": tuple({"name": name, "trade_name": name, "allocation": 0.0, "is_tracker": False,
                             "realtest_compounded": script, "realtest_drawdown_compounded": None,
                             "allocation_basis": None, "allocation_scale": 1.0} for name in names),
        "symbols": ["AAA"], "bar_dates": list(pd.bdate_range("2024-01-01", periods=len(net))),
        "initial_capital": CAPITAL, "equity_curves": np.c_[net.sum(axis=1), net], "strategy_net_equity_curves": net,
        "strategy_initial_capital": np.full(len(names), CAPITAL / len(names)), "has_strategy_cash": True,
        "final_account_cash": float(net[-1].sum()), "account_position_mark": 0.0, "account_ledger_evidence_hash": None,
        "trades": tuple([] for _ in names), "trade_annotations": tuple([] for _ in names),
        "entry_signal_matches": tuple(0 for _ in names), "exposure_notional": None,
        "open_positions": tuple((i, 0, 0) for i in range(len(names))), "cash_in_out": np.zeros(len(net)),
        "realtest_use_combined_equity": True, "selector_snapshots": {}, "selector_scope_ids": tuple(None for _ in names),
        "roll_provenance": None, "roll_cost_policy": None, "roll_cost_source": None, "beta_payload": None,
        "allocator_trace": None, "symbol_data_endings": [], "maintenance_decisions": None,
        "maintenance_terminal_status": None, "target": None, **fields}))


def test_script_strategies_with_separate_cash_have_no_account_offset():
    row = _rows([[50_000, 50_000], [55_000, 50_000]], script=True, shared_cash=False)[0]
    assert row["realtest_start_equity"] == 50_000 and row["realtest_period_allocation"] == [50_000, 50_000]


@pytest.mark.parametrize("script", [None, True])
def test_a_base_at_or_below_zero_makes_the_percentage_unavailable_from_there(script):
    from photontest.app_services.adapters.photontest_adapter import calculate_strategy_metrics

    row = _rows([[60_000, 50_000], [-60_000, 50_000], [-50_000, 50_000], [-40_000, 50_000]], script)[0]
    curve = np.asarray(row["equity_curve_percent"])
    assert np.isfinite(curve[:2]).all() and np.isnan(curve[2:]).all()
    stats = pt.calculate_metrics(row)
    assert all(np.isnan(stats[key]) for key in ("ROR", "MaxDD", "Sharpe")) and stats["NetProfit"] == -90_000
    shown, _ = calculate_strategy_metrics(row, 50_000.)
    assert shown["CAGR"] is shown["MaxDD"] is shown["TotalReturnPct"] is None


def test_an_own_sleeve_that_falls_to_zero_has_no_percentage_from_there():
    rows = _rows([[60_000, 50_000], [-10_000, 50_000], [-5_000, 50_000]], shared_cash=False)
    assert np.isnan(rows[0]["equity_curve_percent"]).tolist() == [False, False, True]
    assert np.isnan(pt.calculate_metrics(rows[0])["ROR"]) and pt.calculate_metrics(rows[0])["NetProfit"] == -55_000
    assert "equity_curve_percent" not in rows[1]


def test_a_deposit_is_not_profit_in_the_app():
    deposit = np.array([[10_000., 0.], [0., 0.]])
    raw = _rows([[60_000, 50_000], [60_000, 50_000]], script=True, owner_cash_flows=deposit)
    app = {row["name"]: row for row in _rts_result_model("run", "book.rts", raw).strategy_metrics}
    assert app["S0"]["NetProfit"] == 0 == app["S0"]["TotalReturnPct"]


def test_one_strategy_with_its_own_allocation_reads_the_same_in_the_app(panel, tmp_path):
    from photontest.realtest_execution import run_rts

    panel.reset_index().to_csv(tmp_path / "bars.csv", index=False)
    raw = run_rts("book.rts", mode="test", source_text=SCRIPT + "    Allocation: S.Equity / 2\n",
                  data=str(tmp_path / "bars.csv"), engine_options=RUST).results
    model = _rts_result_model("run", "book.rts", raw)
    calculator = pt.MetricsCalculator(raw[0])
    assert model.portfolio_metrics["CAGR"] * 100 == pytest.approx(build_report(raw)["book"]["annual_return_pct"])
    assert model.portfolio_metrics["TotalReturnPct"] == pytest.approx((np.prod(1 + calculator.returns) - 1) * 100)
    percent = model.strategy_percent["Strategy: Trend [alloc]"]
    assert percent["percent_base"] == "allocation"
    assert percent["equity_curve_percent"][-1] / percent["percent_start"] == pytest.approx(np.prod(1 + calculator.returns))
    assert np.allclose(calculator.table()["equity"], raw[0]["equity_curve"])  # dollars stay the account's


def test_a_bar_without_money_and_without_profit_is_no_gap():
    """``Allocation: if(on, S.Equity, 0)``: idle bars earn 0 percent, and the percentages go on afterwards."""
    from photontest.engine.results import _percent_curve
    from photontest.metrics.calculator import MetricsCalculator
    row = {"realtest_compounded": True, "realtest_start_equity": 100_000.0, "realtest_period_profit": [0.0, 1_000.0, 0.0, 2_020.0],
           "realtest_period_allocation": [0.0, 100_000.0, 0.0, 101_000.0], "equity_curve": [100_000.0, 101_000.0, 101_000.0, 103_020.0],
           "initial_capital": 100_000.0, "final_equity": 103_020.0, "trades": []}
    start, grown = _percent_curve(None, 0, row, np.array(row["equity_curve"]), 100_000.0, 0.0)
    assert start == 100_000.0 and grown == pytest.approx([100_000.0, 101_000.0, 101_000.0, 103_020.0])
    assert MetricsCalculator(row).returns == pytest.approx([0.0, 0.01, 0.0, 0.02])


def test_the_script_report_has_no_percentage_of_money_at_or_below_zero():
    """A loss on a negative balance printed as a gain in the script's own stats; it follows the calculator now."""
    from photontest.metrics.calculator import MetricsCalculator
    from photontest.realtest_execution import _rts_stat_series

    dates = pd.bdate_range("2024-01-01", periods=3)
    equity = np.array([-10_000., -11_000., -11_000.])
    row = {"realtest_compounded": True, "realtest_start_equity": CAPITAL, "realtest_period_profit": [-110_000., -1_000., 0.],
           "realtest_period_allocation": [CAPITAL, -10_000., -11_000.], "equity_curve": equity, "trades": []}
    config = {"initial_capital": CAPITAL, "strategies": [{"name": "S", "realtest_compounded": True}]}
    data = pd.DataFrame({"C": []}, index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]))
    stats = _rts_stat_series(("S", equity, CAPITAL, [], ["S"]), dates, data, config, {"S": row})
    expected = MetricsCalculator(row).returns
    assert np.allclose(stats["stat_netpct"][:, 0], expected, equal_nan=True) and np.isnan(expected[1:]).all()


def test_one_strategy_has_one_name_in_the_app(panel, tmp_path):
    from photontest.realtest_execution import run_rts
    from photontest.result_helpers import strategy_answer

    panel.reset_index().to_csv(tmp_path / "bars.csv", index=False)
    raw = run_rts("Book.rts", mode="test", source_text=SCRIPT + "    Allocation: S.Equity / 5\n",
                  data=str(tmp_path / "bars.csv"), engine_options=RUST).results
    model = _rts_result_model("run", "Book.rts", raw)
    assert [row["name"] for row in model.strategy_metrics] == ["Trend"]
    assert strategy_answer(model.strategy_metrics, model.strategy_percent)["percentages"] == "percentages are of its allocation"


def test_exposure_has_the_same_base_as_the_other_percentages_of_a_one_strategy_script(panel, tmp_path):
    from photontest.realtest_execution import run_rts

    panel.reset_index().to_csv(tmp_path / "bars.csv", index=False)
    whole, half = (pt.calculate_metrics(run_rts(
        "book.rts", mode="test", source_text=SCRIPT + line, data=str(tmp_path / "bars.csv"),
        engine_options=RUST).results[0]) for line in ("", "    Allocation: S.Equity / 2\n"))
    _same(half, whole)
    assert half["NetProfit"] == pytest.approx(whole["NetProfit"] / 2, rel=0.06)
