"""StatsGroup ``Budget:`` (B1, a PhotonTest extension): each member's sizing rule is scaled by Budget percent.

The importer rewrites each member's template-merged ``Quantity`` text ``q`` to ``(q) * (B / 100)`` before strategy
conversion, so a budgeted script must equal the hand-scaled script exactly, and a script without Budget imports
to exactly the same config as before.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import photontest.rts_import as rts_import
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts

PYTHON_LOOP = {"core": "python", "bar_core": "off"}
RUST = {"core": "rust"}


def _bars(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv = tmp_path / "bars.csv"
    dates = pd.bdate_range("2023-01-02", "2024-06-28")
    rng = np.random.default_rng(3)
    rows = []
    for k in range(4):
        close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
        opens = close * (1 + rng.normal(0, 0.004, len(dates)))
        rows += [(d.strftime("%m/%d/%Y"), f"S{k}", o, max(o, c) * 1.01, min(o, c) * 0.99, c, 1e6)
                 for d, o, c in zip(dates, opens, close)]
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    return csv


def _script(tmp_path, *, dip="QtyType: Percent\n    Quantity: 10", trend="QtyType: Percent\n    Quantity: 20",
            group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: 50", extra=""):
    csv = _bars(tmp_path)
    text = f"""Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full
    SaveAs: b.rtd

Settings:
    DataFile: b.rtd
    AccountSize: 100000

Parameters:
    BudG: 50

Data:
    Vol20: StdDev(C, 20)

Strategy: Dip
    Side: Long
    EntrySetup: C < MA(C, 10) * 0.98
    ExitRule: BarsHeld >= 3
    {dip}
    MaxPositions: 3

Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, 20)
    ExitRule: C < MA(C, 20)
    {trend}
    MaxPositions: 2

{group}
{extra}"""
    script = tmp_path / "b.rts"
    script.write_text(text)
    return script, {str(csv): str(csv)}


def _run(script, bindings, options):
    result = run_rts(script, file_bindings=bindings, engine_options=dict(options))
    if options.get("core") == "rust":
        assert result.core_path == "rust"
    return result


def _assert_same_run(a, b):
    rows_a = {r["strategy_name"]: r for r in a.results}
    rows_b = {r["strategy_name"]: r for r in b.results}
    assert rows_a.keys() == rows_b.keys()
    assert sum(len(r.get("trades") or []) for r in a.results) > 20
    for name in rows_a:
        for key in ("trades", "equity_curve", "portfolio_equity_curve", "final_equity", "position_history",
                    "order_history", "realtest_period_profit"):
            np.testing.assert_equal(rows_a[name].get(key), rows_b[name].get(key), err_msg=f"{name}.{key}")
    pd.testing.assert_frame_equal(a.tables["stats"], b.tables["stats"])


def _imported(script, bindings):
    return import_rts(script, file_bindings=bindings, read_bars=False)


def _budget_errors(notes):
    return [n for n in notes if n.level == "error" and n.path.endswith(".Budget") and "statsgroup." in n.path
            and "NOT imported" not in n.message]


@pytest.mark.parametrize("options", [PYTHON_LOOP, RUST], ids=["python", "rust"])
def test_budget_percent(tmp_path, options):
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    budget = _run(*_script(tmp_path / "a"), options)
    hand = _run(*_script(tmp_path / "b", dip="QtyType: Percent\n    Quantity: 5",
                         trend="QtyType: Percent\n    Quantity: 10", group="StatsGroup: Book\n    Using: Dip, Trend"),
                options)
    _assert_same_run(budget, hand)
    unscaled = _run(*_script(tmp_path / "c", group="StatsGroup: Book\n    Using: Dip, Trend"), options)
    assert budget.results[0]["trades"] != unscaled.results[0]["trades"]


def test_budget_value_shares(tmp_path):
    kwargs = dict(dip="QtyType: Value\n    Quantity: 10000", trend="QtyType: Shares\n    Quantity: 100")
    script, bindings = _script(tmp_path / "a", **kwargs)
    config, notes = _imported(script, bindings)
    assert not [n for n in notes if n.level == "error"]
    quantities = {s["name"]: s["quantity"] for s in config["strategies"]}
    assert quantities == {"Dip": 5000.0, "Trend": 50.0}
    hand = _script(tmp_path / "b", dip="QtyType: Value\n    Quantity: 5000", trend="QtyType: Shares\n    Quantity: 50",
                   group="StatsGroup: Book\n    Using: Dip, Trend")
    _assert_same_run(_run(script, bindings, PYTHON_LOOP), _run(*hand, PYTHON_LOOP))


@pytest.mark.parametrize("options", [PYTHON_LOOP, RUST], ids=["python", "rust"])
def test_budget_formula_quantity(tmp_path, options):
    if options is RUST:
        pytest.importorskip("photon_rust_core")
    budget = _script(tmp_path / "a", dip="QtyType: Shares\n    Quantity: 2000 / Vol20")
    hand = _script(tmp_path / "b", dip="QtyType: Shares\n    Quantity: (2000 / Vol20) * (50 / 100)",
                   trend="QtyType: Percent\n    Quantity: 10", group="StatsGroup: Book\n    Using: Dip, Trend")
    assert _imported(*budget)[0]["strategies"] == _imported(*hand)[0]["strategies"]
    _assert_same_run(_run(*budget, options), _run(*hand, options))


def test_budget_parameter(tmp_path):
    named = _script(tmp_path / "a", group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: budg")
    literal = _script(tmp_path / "b")
    config, notes = _imported(*named)
    assert not [n for n in notes if n.level == "error"]
    assert {s["name"]: s["quantity"] for s in config["strategies"]} == {"Dip": 0.05, "Trend": 0.1}
    _assert_same_run(_run(*named, PYTHON_LOOP), _run(*literal, PYTHON_LOOP))


def test_budget_from_template(tmp_path):
    """The rule scales the template-merged Quantity, keeping the authored key spelling."""
    templated = _script(tmp_path / "a", dip="Using: Sizing", extra="Template: Sizing\n    QtyType: Percent\n    quantity: 10\n")
    config, notes = _imported(*templated)
    assert not [n for n in notes if n.level == "error"]
    assert next(s for s in config["strategies"] if s["name"] == "Dip")["quantity"] == 0.05


REFUSALS = {
    "two_budgeted_groups": dict(extra="StatsGroup: Other\n    Using: Dip\n    Budget: 20\n"),
    "combined": dict(group="StatsGroup: Book\n    Using: Dip, Trend\n\nCombined:\n    Budget: 50"),
    "formula": dict(group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: BudG * 2"),
    "library_name": dict(group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: Vol20"),
    "zero": dict(group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: 0"),
    "negative": dict(group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: -10"),
    "start_percent": dict(dip="QtyType: Percent\n    Quantity: 10\n    StartPercent: 50"),
    "allocation": dict(dip="QtyType: Percent\n    Quantity: 10\n    Allocation: 50000"),
    "qty_final": dict(dip="QtyType: Percent\n    Quantity: 10\n    QtyFinal: Min(Quantity, 100)"),
    "exit_qty": dict(dip="QtyType: Percent\n    Quantity: 10\n    ExitQty: Shares / 2"),
    "exit_limit_qty": dict(dip="QtyType: Percent\n    Quantity: 10\n    ExitLimit: C * 1.1\n    ExitLimitQty: 10"),
    "exit_stop_qty": dict(dip="QtyType: Percent\n    Quantity: 10\n    ExitStop: C * 0.9\n    ExitStopQty: 10"),
    "no_quantity": dict(dip="QtyType: Percent"),
    "benchmark": dict(group="StatsGroup: Book\n    Using: Dip, Trend, Bench\n    Budget: 50",
                      extra="Benchmark: Bench\n    Side: Long\n    EntrySetup: Symbol = $S0\n    Quantity: 10\n"),
    "tracker_member": dict(dip="QtyType: Percent\n    Quantity: 10\n    Tracker: Visible",
                           group="StatsGroup: Book\n    Using: Dip_track, Trend\n    Budget: 50"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_budget_refusals(tmp_path, case):
    script, bindings = _script(tmp_path, **REFUSALS[case])
    _config, notes = _imported(script, bindings)
    errors = _budget_errors(notes)
    assert errors, [(n.level, n.path, n.message) for n in notes]
    diagnostics = check_rts(script, file_bindings=bindings)
    assert any(d.severity == "error" and "Budget" in d.message for d in diagnostics)


def test_caps_only_overlap_is_fine(tmp_path):
    script, bindings = _script(tmp_path, extra="StatsGroup: Caps\n    Using: Dip\n    MaxPositions: 2\n")
    _config, notes = _imported(script, bindings)
    assert not [n for n in notes if n.level == "error"]


def test_budget_sum_warns(tmp_path):
    script, bindings = _script(tmp_path, group="StatsGroup: A\n    Using: Dip\n    Budget: 60\n\n"
                                               "StatsGroup: B\n    Using: Trend\n    Budget: 60")
    config, notes = _imported(script, bindings)
    assert not [n for n in notes if n.level == "error"]
    assert any(n.level == "warning" and "120" in n.message and "Budget" in n.message for n in notes)
    assert {s["name"]: s["quantity"] for s in config["strategies"]} == {"Dip": 0.06, "Trend": 0.12}
    assert _run(script, bindings, PYTHON_LOOP).results[0]["trades"]


def test_budget_caps_unchanged(tmp_path):
    """Caps stay book-relative: Budget does not scale a group's MaxExposure or MaxPositions."""
    caps = "\n    MaxExposure: 30\n    MaxPositions: 3"
    script, bindings = _script(tmp_path / "a", group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: 50" + caps)
    hand = _script(tmp_path / "b", dip="QtyType: Percent\n    Quantity: 5", trend="QtyType: Percent\n    Quantity: 10",
                   group="StatsGroup: Book\n    Using: Dip, Trend" + caps)
    groups = {g["id"]: g for g in _imported(script, bindings)[0]["groups"]}
    assert groups["Book"]["max_gross_exposure"] == 0.3 and groups["Book"]["max_positions"] == 3
    assert _imported(script, bindings)[0]["groups"] == _imported(*hand)[0]["groups"]
    _assert_same_run(_run(script, bindings, PYTHON_LOOP), _run(*hand, PYTHON_LOOP))


def test_budget_trackers(tmp_path):
    """A tracker copies its scaled member; group statistics equal the hand-scaled book."""
    tracked = "QtyType: Percent\n    Quantity: 10\n    Tracker: Visible"
    budget = _script(tmp_path / "a", dip=tracked)
    hand = _script(tmp_path / "b", dip="QtyType: Percent\n    Quantity: 5\n    Tracker: Visible",
                   trend="QtyType: Percent\n    Quantity: 10", group="StatsGroup: Book\n    Using: Dip, Trend")
    config = _imported(*budget)[0]
    assert {s["name"]: s["quantity"] for s in config["strategies"]} == {"Dip": 0.05, "Dip_track": 0.05, "Trend": 0.1}
    a, b = _run(*budget, PYTHON_LOOP), _run(*hand, PYTHON_LOOP)
    _assert_same_run(a, b)
    assert "Book" in set(a.tables["stats"]["Strategy"])


def test_no_budget_identical(tmp_path, monkeypatch):
    """Without Budget the rewrite is the identity: configs equal an import that skips the step entirely."""
    from pathlib import Path
    fixtures = sorted(Path(__file__).parent.joinpath("fixtures").rglob("*.rts"))
    texts = {p: p.read_text(errors="ignore").casefold() for p in fixtures}
    sample = [p for p in fixtures if "statsgroup" in texts[p] and "budget:" not in texts[p]][:15]
    sample += [_script(tmp_path, group="StatsGroup: Book\n    Using: Dip, Trend")[0]]
    assert len(sample) >= 5

    def imported(path):
        try:
            config, notes = import_rts(path, read_bars=False)
        except Exception as exc:  # the fixture's own refusal, the same on both sides
            return type(exc).__name__, str(exc)
        return config, [(n.level, n.path, n.message) for n in notes]

    with_step = [imported(p) for p in sample]
    calls = []
    monkeypatch.setattr(rts_import, "_apply_group_budgets",
                        lambda strategies, *args, **kwargs: calls.append(1) or strategies)
    without_step = [imported(p) for p in sample]
    assert calls
    assert with_step == without_step


OPTIMIZE = """
Results:
    Score: S.Equity

OptimizeSettings:
    OptNoDialog: True
    OptimizeMode: Combinatorial
    OptScoreCol: Score
    OptSortResults: False
    OptKeepNoTrades: True
"""


def test_budget_parameter_optimize(tmp_path):
    """A Parameters Budget stays a name in the rewritten Quantity, so an optimize sweep over it scales the size."""
    script, bindings = _script(tmp_path / "a", group="StatsGroup: Book\n    Using: Dip, Trend\n    Budget: BudG",
                               extra=OPTIMIZE)
    script.write_text(script.read_text().replace("BudG: 50", "BudG: 25, 50 {x}"))
    optimized = run_rts(script, file_bindings=bindings, mode="optimize", engine_options=dict(PYTHON_LOOP))
    for budget in (25, 50):
        trial = next(t for t in optimized.optimization.trials if t.config == {"BudG": budget})
        hand = _run(*_script(tmp_path / f"h{budget}", group=f"StatsGroup: Book\n    Using: Dip, Trend\n    Budget: {budget}"),
                    PYTHON_LOOP)
        book = next(r for r in hand.results if r["strategy_name"] == "PORTFOLIO")["trades"]
        strip = lambda trades: [{k: v for k, v in t.items() if k != "strategy"} for t in trades]  # noqa: E731
        assert len(trial.trades) > 20 and strip(trial.trades) == strip(book)
