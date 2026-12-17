"""Strategy entry caps: pinned native f_maxentries_1/2/99 fill outcomes.

RealTest 2.0.99.22 split ObsPrice controls fill BBB, then CCC, then DDD
on September 3 and 4. AAA has the highest score but never touches its limit.
The small panel below reproduces those inputs without an external fixture path.
Daily BarDate import is independently refused today; the same decision dates
are expressed by their one-based BarNum values (August 30 = 5, September 3 = 6).
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
import photontest.engine.run as run_module
from photontest.engine.state_digest import state_digest
from photontest.realtest_execution import _engine_options
from photontest.rts_import import import_rts


FIELDS = """    Side: Long
    EntrySetup: BarNum=5 or BarNum=6
    EntryTime: Intraday
    ExitRule: BarNum=6
    ExitTime: NextOpen
    Quantity: 10
    QtyType: Shares
    QtyRound: 0
    Commission: 0
    Slippage: 0
    EntryLimit: 90
    SetupScore: Extra
    EntryScore: Extra
    MaxSetups: 4
    MaxPositions: 4
"""


def _import(tmp_path, source):
    path = tmp_path / "caps.rts"
    path.write_text(source)
    config, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    return config


def _panel():
    dates = pd.bdate_range("2024-08-26", "2024-09-20").difference(
        pd.DatetimeIndex(["2024-09-02"]))
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB", "CCC", "DDD"]],
                                      names=["date", "symbol"])
    return pd.DataFrame({"O": 100., "H": 105., "L": [99., 80., 80., 80.] * len(dates),
                         "C": 100., "V": 1000., "Extra": [4., 3., 2., 1.] * len(dates)},
                        index=index)


def _run(config, bar_core, monkeypatch):
    paths = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    with monkeypatch.context() as patch:
        patch.setattr(run_module, "run_simulation", capture)
        options = {**config["engine_options"], **_engine_options(config, {}),
                   "bar_core": bar_core, "fee_bps": 0., "slippage_bps": 0.}
        options.pop("initial_capital", None)
        result = run_module.run_backtest(
            build_advanced_strategies_from_config(PortfolioConfig.from_dict(config)),
            _panel(), 10000., options)
    assert paths == (["core"] if bar_core == "auto" else [None])
    return result


def _trades(result):
    rows = result if isinstance(result, list) else [result]
    return [trade for row in rows if row.get("strategy_name") != "PORTFOLIO"
            for trade in row["trades"]]


@pytest.mark.parametrize("limit,symbols", [(1, ["BBB"]), (2, ["BBB", "CCC"]),
                                           (99, ["BBB", "CCC", "DDD"]), (0, [])])
def test_native_fill_order_and_same_open_exit_release(tmp_path, monkeypatch, limit, symbols):
    config = _import(tmp_path, "Strategy: Limited\n" + FIELDS + f"    MaxEntries: {limit}\n")
    groups = config["engine_options"]["stats_groups"]
    assert groups["__strategy_caps_0_Limited"] == {"strategies": ["Limited"], "max_entries": str(limit)}
    loop = _run(config, "off", monkeypatch)
    core = _run(config, "auto", monkeypatch)
    assert state_digest(core) == state_digest(loop)
    trades = _trades(core)
    assert [trade["symbol"] for trade in trades] == symbols * 2
    assert [trade["entry_date"] for trade in trades] == [5] * len(symbols) + [6] * len(symbols)
    assert all(trade["entry_price"] == 90. and trade["shares"] == 10. for trade in trades)


@pytest.mark.parametrize("strategy_limit,group_limit,count", [(1, 2, 1), (2, 1, 1)])
def test_strategy_limit_overlaps_authored_group(tmp_path, monkeypatch, strategy_limit, group_limit, count):
    config = _import(tmp_path, "Strategy: Limited\n" + FIELDS +
                     f"    MaxEntries: {strategy_limit}\nStatsGroup: Book\n"
                     f"    Using: Limited\n    MaxEntries: {group_limit}\n")
    loop = _run(config, "off", monkeypatch)
    core = _run(config, "auto", monkeypatch)
    assert state_digest(loop) == state_digest(core)
    assert [trade["symbol"] for trade in _trades(core)] == ["BBB"] * (count * 2)


def test_template_dynamic_formula_preserves_scalar_parameter_and_position_context(tmp_path, monkeypatch):
    config = _import(tmp_path, "Parameters:\n    Slots: 2\nTemplate: Common\n" + FIELDS +
                     "    MaxEntries: Max(0, Slots - S.Positions)\n"
                     "Strategy: Limited\n    Using: Common\n")
    group = config["engine_options"]["stats_groups"]["__strategy_caps_0_Limited"]
    assert group["max_entries"] == "rt_max(0, (slots - poscount))"
    loop = _run(config, "off", monkeypatch)
    core = _run(config, "auto", monkeypatch)
    assert state_digest(loop) == state_digest(core)
    assert [trade["symbol"] for trade in _trades(core)] == ["BBB", "CCC"] * 2
    # Without exits, carried positions reduce the next period's frozen allowance.
    config["strategies"][0]["exit_rule"] = "False"
    core = _run(config, "auto", monkeypatch)
    assert [trade["symbol"] for trade in _trades(core)] == ["BBB", "CCC"]


@pytest.mark.parametrize("visibility,tracker", [("Visible", "Limited_track"),
                                                ("Hidden", "_Limited_track")])
def test_generated_tracker_gets_its_own_entry_cap(tmp_path, monkeypatch, visibility, tracker):
    config = _import(tmp_path, "Template: Common\n" + FIELDS +
                     f"    MaxEntries: 1\n    Tracker: {visibility}\n"
                     "Strategy: Limited\n    Using: Common\n")
    groups = config["engine_options"]["stats_groups"]
    assert {tuple(group["strategies"]): group["max_entries"] for group in groups.values()} == {
        ("Limited",): "1", (tracker,): "1"}
    loop = _run(config, "off", monkeypatch)
    core = _run(config, "auto", monkeypatch)
    assert state_digest(loop) == state_digest(core)
    assert {row["strategy_name"]: [t["symbol"] for t in row["trades"]]
            for row in core if row["strategy_name"] != "PORTFOLIO"} == {
                "Limited": ["BBB", "BBB"], tracker: ["BBB", "BBB"]}


@pytest.mark.parametrize("formula,message", [("C", "scalar formulas and S.Positions only"),
                                            ("1.5", "finite nonnegative integer"),
                                            ("-1", "finite nonnegative integer")])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_existing_group_formula_errors_remain_clear(tmp_path, monkeypatch, formula, message, bar_core):
    config = _import(tmp_path, "Strategy: Limited\n" + FIELDS + f"    MaxEntries: {formula}\n")
    with pytest.raises(ValueError, match=message):
        _run(config, bar_core, monkeypatch)


@pytest.mark.parametrize("group_name", ["__strategy_caps_0_Limited", "__STRATEGY_CAPS_0_LIMITED"])
def test_generated_cap_name_collision_is_an_error_and_preserves_authored_group(tmp_path, group_name):
    path = tmp_path / "collision.rts"
    path.write_text("Strategy: Limited\n" + FIELDS + "    MaxEntries: 1\n"
                    f"StatsGroup: {group_name}\n    Using: Limited\n    MaxEntries: 99\n")
    config, notes = import_rts(path)
    errors = [note for note in notes if note.level == "error"]
    assert len(errors) == 1
    assert "Generated strategy cap group name collision" in errors[0].message
    assert list(config["engine_options"]["stats_groups"]) == [group_name]
    assert config["engine_options"]["stats_groups"][group_name]["max_entries"] == "99"
