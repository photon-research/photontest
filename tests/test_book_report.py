"""B18 book report: leave-one-out with Newey-West t, null controls, stress, capacity, beta and the A2 netting view."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.research import book_report
from photontest.research.book_report import (
    build_book_report, capacity_table, netting_view, newey_west_t, null_control_delta, write_book_report_html,
)
from photontest.rts_variants import run_script

BOOK = """Settings:
    StartDate: 2024-06-03
    EndDate: Latest
    AccountSize: 100000
Template: Base
    QtyType: Shares
    EntryTime: ThisClose
    ExitTime: ThisClose
    ExitRule: BarsHeld >= 3
    Commission: 0.01 * Shares
Strategy: a
    Using: Base
    Side: Long
    Quantity: 100
    EntrySetup: Symbol = $AAA and BarNum % 7 = 1
Strategy: b
    Using: Base
    Side: Short
    Quantity: 60
    EntrySetup: Symbol = $AAA and BarNum % 7 = 1
Strategy: c
    Using: Base
    Side: Long
    Quantity: 50
    EntrySetup: Symbol = $BBB and BarNum % 5 = 2
StatsGroup: AB
    Using: a, b
StatsGroup: OnlyC
    Using: c
"""


def _bars():
    dates = pd.bdate_range("2024-06-03", "2025-06-30")
    rng = np.random.default_rng(7)
    rows = []
    for symbol, start in (("AAA", 100.0), ("BBB", 50.0), ("SPY", 400.0)):
        close = start * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(dates))))
        opens = close * np.exp(rng.normal(0, 0.004, len(dates)))
        for day, o, c in zip(dates, opens, close):
            o, c = round(float(o), 2), round(float(c), 2)
            rows.append((day.date().isoformat(), symbol, o, max(o, c) + 0.5, min(o, c) - 0.5, c, 1_000_000))
    return pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"])


@pytest.fixture
def book(tmp_path):
    bars = _bars()
    # SPY is the benchmark only: the strategies never trade it.
    bars.to_csv(tmp_path / "bars.csv", index=False)
    path = tmp_path / "book.rts"
    path.write_text(BOOK)
    return path, str(tmp_path / "bars.csv")


def test_newey_west_matches_hand_formula():
    rng = np.random.default_rng(3)
    x = np.zeros(500)
    for i in range(1, len(x)):
        x[i] = 0.5 * x[i - 1] + rng.normal(0.001, 0.01)
    for lags in (None, 5):
        t, used = newey_west_t(x, lags=lags)
        n = len(x)
        expected_lags = math.floor(4 * (n / 100) ** (2 / 9)) if lags is None else lags
        assert used == expected_lags
        d = x - x.mean()
        s = sum(d[i] * d[i] for i in range(n)) / n
        for lag in range(1, expected_lags + 1):
            weight = 1 - lag / (expected_lags + 1)
            s += 2 * weight * sum(d[i] * d[i - lag] for i in range(lag, n)) / n
        assert t == pytest.approx(x.mean() / math.sqrt(s / n), rel=1e-12)


def test_null_control_delta_zero_and_perturbed_fails():
    curve = {"dates": ["2025-01-02", "2025-01-03"], "values": [100000.0, 100012.5]}
    assert null_control_delta(curve, dict(curve)) == 0.0
    with pytest.raises(RuntimeError, match="Null control"):
        null_control_delta(curve, {"dates": curve["dates"], "values": [100000.0, 100012.5 + 1e-9]})
    with pytest.raises(RuntimeError, match="Null control"):
        null_control_delta(curve, {"dates": ["2025-01-02"], "values": [100000.0]})


def _hand_data():
    index = pd.MultiIndex.from_product([pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]),
                                        ["AAA"]], names=["date", "symbol"])
    return pd.DataFrame({"O": [9.0, 10.0, 11.0, 12.0], "C": [10.0, 11.0, 12.0, 13.0]}, index=index)


def _hand_trades():
    # A long 100 and B short 60 of AAA, both filled at bar 1's close; A exits at bar 3's open, B at bar 3's close.
    return [
        {"strategy": "A", "symbol": "AAA", "side": "long", "shares": 100.0, "entry_date": 1, "exit_date": 3,
         "entry_price": 11.0, "exit_price": 12.0, "entry_commission": 1.0, "exit_commission": 1.0, "point_value": 1.0},
        {"strategy": "B", "symbol": "AAA", "side": "short", "shares": 60.0, "entry_date": 1, "exit_date": 3,
         "entry_price": 11.0, "exit_price": 13.0, "entry_commission": 0.6, "exit_commission": 0.6, "point_value": 1.0},
    ]


def test_netting_hand_case():
    data = _hand_data()
    dates = list(data.index.get_level_values("date"))
    view = netting_view(_hand_trades(), data, dates)
    daily = view["daily"]
    # Held at the closes of bars 1 and 2: gross 160 shares, netted 40.
    assert daily["gross"].tolist() == [0.0, 160 * 11.0, 160 * 12.0, 0.0]
    assert daily["netted"].tolist() == [0.0, 40 * 11.0, 40 * 12.0, 0.0]
    # Only the shared close fill nets: 60 shares on both legs at each leg's commission per share.
    assert view["summary"]["commission_saved"] == pytest.approx(60 * 0.01 + 60 * 0.01)
    assert view["summary"]["commission_basis"] == "linear_cost_estimate"
    assert view["by_symbol"].loc["AAA", "commission_saved"] == pytest.approx(1.2)


def test_capacity_hand_case():
    # 20 days of $1 million before the entry, one far larger day (the entry's), then the exit.
    days = pd.bdate_range("2024-12-02", periods=23)
    data = pd.DataFrame({"C": 10.0, "V": [1e5] * 20 + [9e9, 1e5, 9e9]},
                        index=pd.MultiIndex.from_product([days, ["AAA"]], names=["date", "symbol"]))
    dates = list(days)
    trades = [{**trade, "entry_date": 20, "exit_date": 22} for trade in _hand_trades()]
    table = capacity_table(trades, data, dates, {"AB": ["A", "B"], "OnlyA": ["A"]}, scale=10.0)
    only_a = table.set_index("unit").loc["OnlyA"]
    # Entry 100 x 11 x 10 and exit 100 x 12 x 10, both beside a usual day of 1e6.
    ratios = np.array([100 * 11.0 * 10 / 1e6, 100 * 12.0 * 10 / 1e6])
    assert only_a["fills"] == 2
    assert only_a["p50"] == pytest.approx(np.percentile(ratios, 50))
    assert only_a["p95"] == pytest.approx(np.percentile(ratios, 95))
    assert only_a["max"] == pytest.approx(ratios.max())
    assert table.set_index("unit").loc["AB", "fills"] == 4
    assert capacity_table(trades, data.assign(V=0.0), dates, {"AB": ["A", "B"]}) is None


def test_report_on_book(book):
    path, bars = book
    report = build_book_report(path, data=bars, benchmark="SPY", workers=1, inactive_control=True)
    assert [c["control"] for c in report["null_controls"]] == ["identity", "inactive strategy"]
    assert all(c["max_abs_diff"] == 0.0 for c in report["null_controls"])
    assert report["units"] == {"AB": ["a", "b"], "OnlyC": ["c"]}
    assert report["core"]["base"]["core_path"]
    assert all("core_path" in run for run in report["core"]["runs"])

    # The OnlyC delta equals the book minus an independent run without c.
    base = run_script(path, data=bars)
    without = run_script(path, data=bars, drop=["c"])

    def returns(result):
        row = next(r for r in result.results if r["strategy_name"] == "PORTFOLIO")
        return pd.Series(row["equity_curve"], index=pd.to_datetime(row["bar_dates"])).pct_change().dropna()

    delta = returns(base) - returns(without)
    loo = report["leave_one_out"].set_index(["unit", "period"])
    row = loo.loc[("OnlyC", "full")]
    assert row["mean_daily_delta"] == pytest.approx(delta.mean(), rel=1e-9)
    assert row["annual_delta"] == pytest.approx(delta.mean() * 252, rel=1e-9)
    assert row["t_stat"] == pytest.approx(newey_west_t(delta.to_numpy())[0], rel=1e-9)
    assert loo.loc[("Null control (identity)", "full"), "mean_daily_delta"] == 0.0
    assert loo.loc[("OnlyC", "2025+"), "days"] == (delta.index >= "2025-01-01").sum()

    # Netting: a and b open the same AAA close fill together, so every pair nets 60 shares on both legs.
    netting = report["netting"]
    assert netting["summary"]["commission_basis"] == "linear_cost_estimate"
    trades = [t for t in next(r for r in base.results if r["strategy_name"] == "PORTFOLIO")["trades"]
              if t["strategy"] == "b"]
    # A pair entered on the last close is liquidated at that close too: all four fills net, 160 shares a side.
    same_bar = sum(t["entry_date"] == t["exit_date"] for t in trades)
    expected = (len(trades) - same_bar) * 2 * (60 * 0.01) * 2 + same_bar * (1.0 + 0.6) * 2
    assert netting["summary"]["commission_saved"] == pytest.approx(expected, rel=1e-6)
    assert netting["summary"]["offset_share"] > 0

    beta = report["beta"].set_index("unit")
    assert set(beta.index) == {"Book", "AB", "OnlyC"}
    assert isinstance(beta.loc["OnlyC", "beta"], float)
    assert report["capacity"].set_index("unit").loc["OnlyC", "p95"] > 0
    assert set(report["stress"]["episode"]) == {"2025 tariff shock"}


def test_report_fails_loudly_when_identity_control_moves(book, monkeypatch):
    path, bars = book
    original = book_report.variant_source

    def perturbed(script, **kwargs):
        text = original(script, **kwargs)
        return text.replace("Quantity: 50", "Quantity: 51") if kwargs.get("keep") else text

    monkeypatch.setattr(book_report, "variant_source", perturbed)
    with pytest.raises(RuntimeError, match="Null control"):
        build_book_report(path, data=bars, workers=1)


def test_strategy_units_and_bad_arguments(book):
    path, bars = book
    with pytest.raises(ValueError, match="units"):
        build_book_report(path, data=bars, units="sleeves")
    with pytest.raises(TypeError, match="mode"):
        build_book_report(path, data=bars, mode="optimize")
    report = build_book_report(path, data=bars, units="strategies", benchmark="NOPE", workers=1)
    assert report["units"] == {"a": ["a"], "b": ["b"], "c": ["c"]}
    assert (report["beta"]["beta"] == "n/a").all()
    assert any("NOPE" in w for w in report["warnings"])


def _layout():
    for root in (Path(__file__).resolve().parents[2],):
        candidate = root / "prompts/templates/report_table_layout.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("report_table_layout", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    pytest.skip("workspace report_table_layout module not available")


def test_html_with_layout_module(book, tmp_path):
    layout = _layout()
    path, bars = book
    report = build_book_report(path, data=bars, workers=1)
    out = write_book_report_html(report, tmp_path / "report.html", layout)
    page = out.read_text()
    assert "plotly-bundle-gz" in page and "background:#111" in page
    assert "annual_delta_full" in page and "annual_delta_2025+" in page
    assert "linear-cost estimate" in page and "linear_proxy" in page
