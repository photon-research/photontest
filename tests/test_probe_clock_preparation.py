"""Probe preparation parity for explicit source and decision clocks."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    probe_entry_signal_matches,
)
from photontest.engine.run import run_backtest


def _hourly_frame() -> pd.DataFrame:
    rows = []
    for day in range(4):
        for hour in (9, 10, 11):
            timestamp = pd.Timestamp("2025-01-06", tz="UTC") + pd.Timedelta(
                days=day, hours=hour
            )
            close = 100.0 + day * 100.0 + hour
            rows.append(
                (timestamp, "AAA", close, close + 1, close - 1, close, 10.0)
            )
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def test_probe_matches_normal_compile_for_daily_data_and_hourly_strategy():
    frame = _hourly_frame()
    options = {
        "timeframe": "1h",
        "bar_label": "end",
        "library": {"Trend": "C > C[1]"},
        "data_definitions": {
            "DailyTrend": {"expression": "Trend", "bar_size": "1d"}
        },
    }
    strategies = [
        AdvancedStrategy(
            name="daily-data",
            side="long",
            decision_timeframe="1d",
            entry_setup="DailyTrend",
            exit_rule="False",
            qty_type="shares",
            quantity=1,
            entry_time="this_close",
        ),
        AdvancedStrategy(
            name="hourly",
            side="long",
            decision_timeframe="1h",
            entry_setup="C > C[1]",
            exit_rule="False",
            qty_type="shares",
            quantity=1,
            entry_time="this_close",
        ),
    ]

    for strategy in strategies:
        probe = probe_entry_signal_matches(
            strategy, frame, max_dates=100, engine_options=options
        )
        normal = run_backtest(
            [strategy], frame, initial_capital=100_000.0, options=options
        )
        assert not probe.get("error")
        assert probe["entry_matches"] == normal["entry_signal_matches"]
        assert probe["total_bars"] == len(frame)


def test_agent_probe_forwards_library_and_data_definitions(monkeypatch):
    from photontest.app_services.domain.portfolio_config import (
        PortfolioConfig,
        StrategyConfig,
    )
    import photontest_agent.session as agent_session_module
    from photontest_agent import AgentSession

    seen = {}

    monkeypatch.setattr(
        agent_session_module,
        "load_data",
        lambda spec, emit_progress=None: _hourly_frame(),
    )
    monkeypatch.setattr(
        agent_session_module,
        "build_strategies_from_config",
        lambda config: [SimpleNamespace(name="S1")],  # the probe names each strategy (P1-14)
    )

    def fake_probe(strategy, data, max_dates=1500, *, engine_options=None):
        seen["engine_options"] = dict(engine_options or {})
        return {
            "total_bars": len(data),
            "entry_matches": 1,
            "match_rate": 1.0 / len(data),
            "symbols_with_matches": 1,
            "total_symbols": 1,
            "sampled": True,
        }

    monkeypatch.setattr(agent_session_module, "probe_entry_signal_matches", fake_probe)
    config = PortfolioConfig(
        name="clocked",
        data_source="demo_etf",
        start_date="2025-01-01",
        end_date="2025-01-10",
        library={"DailyTrend": "C > C[1]"},
        data_definitions={
            "DailyData": {"expression": "C > C[1]", "bar_size": "1d"}
        },
        sessions={"rth": "09:30-16:00"},
        strategies=[
            StrategyConfig(name="S1", entry_setup="DailyData", session="rth")
        ],
    )
    restored = PortfolioConfig.from_dict(config.to_dict())
    result = AgentSession().probe_signals(
        restored,
        data_source="demo_etf",
        start_date=restored.start_date,
        end_date=restored.end_date,
        engine_options={"timeframe": "1h"},
    )

    assert "error" not in result
    assert seen["engine_options"]["timeframe"] == "1h"
    assert seen["engine_options"]["library"] == restored.library
    assert seen["engine_options"]["data_definitions"] == restored.data_definitions
    assert seen["engine_options"]["sessions"] == restored.sessions


def test_agent_probe_resolves_managed_timeframe_sources(monkeypatch):
    from photontest.app_services.domain.portfolio_config import (
        PortfolioConfig,
        StrategyConfig,
    )
    import photontest_agent.session as agent_session_module
    from photontest_agent import AgentSession

    primary = _hourly_frame()
    daily = _hourly_frame().copy()
    seen = {}

    monkeypatch.setattr(
        agent_session_module,
        "load_data",
        lambda spec, emit_progress=None: primary,
    )
    monkeypatch.setattr(
        agent_session_module,
        "load_timeframe_sources",
        lambda spec, emit_progress=None: {"1d": daily},
    )
    monkeypatch.setattr(
        agent_session_module,
        "build_strategies_from_config",
        lambda config: [SimpleNamespace(name="S1")],  # the probe names each strategy (P1-14)
    )

    def fake_probe(strategy, data, max_dates=1500, *, engine_options=None):
        seen["data"] = data
        seen["options"] = engine_options
        return {
            "total_bars": len(data),
            "entry_matches": 0,
            "match_rate": 0.0,
            "symbols_with_matches": 0,
            "total_symbols": 1,
            "sampled": True,
        }

    monkeypatch.setattr(agent_session_module, "probe_entry_signal_matches", fake_probe)
    config = PortfolioConfig(
        name="managed-source",
        data_source="demo_etf",
        start_date="2025-01-01",
        end_date="2025-01-10",
        strategies=[StrategyConfig(name="S1", entry_setup="C > C[1]")],
    )
    descriptor = {
        "1d": {
            "data_source": "daily.csv",
            "start_date": "2024-01-01",
            "end_date": "2025-01-10",
        }
    }

    result = AgentSession().probe_signals(
        config,
        data_source="demo_etf",
        start_date=config.start_date,
        end_date=config.end_date,
        engine_options={"timeframe": "1h", "tf_data": descriptor},
    )

    assert "error" not in result
    assert seen["data"] is primary
    assert seen["options"]["tf_data"]["1d"] is daily


def test_probe_matches_normal_compile_with_scalar_parameters_and_runtime_library():
    frame = _hourly_frame().copy()
    frame.attrs.update(timeframe="1d", bar_label="end")
    options = {
        "timeframe": "1d",
        "bar_label": "end",
        "parameters": {"threshold": 100.0},
        "library": {
            "Trend": "C > C[1]",
            "stop_mult": "0.95",
            "stop_px": "stop_mult * FillPrice",
            "damage_stop": "C < stop_px",
        },
    }
    strategy = AdvancedStrategy(
        name="parameterized",
        side="long",
        entry_setup="Trend and BarNum > 0 and C > threshold",
        exit_rule="damage_stop or BarsHeld >= 2",
        qty_type="shares",
        quantity=1,
        entry_time="this_close",
    )

    probe = probe_entry_signal_matches(
        strategy, frame, max_dates=100, engine_options=options
    )
    normal = run_backtest(
        [strategy], frame, initial_capital=100_000.0, options=options
    )

    assert not probe.get("error")
    assert probe["entry_matches"] == normal["entry_signal_matches"]


def test_probe_matches_normal_compile_for_pair_extern_rolling_indicator():
    frame = _hourly_frame()
    other = frame.copy()
    other.index = pd.MultiIndex.from_arrays(
        [
            other.index.get_level_values("date"),
            ["BBB"] * len(other),
        ],
        names=["date", "symbol"],
    )
    other.loc[:, ["O", "H", "L", "C"]] *= 2.0
    frame = pd.concat([frame, other]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    options = {"timeframe": "1h", "bar_label": "end"}
    strategy = AdvancedStrategy(
        name="pair",
        side="long",
        entry_setup="Correl(C, Extern(BBB, C), 3) > -2",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        entry_time="this_close",
    )

    probe = probe_entry_signal_matches(
        strategy, frame, max_dates=100, engine_options=options
    )
    normal = run_backtest(
        [strategy], frame, initial_capital=100_000.0, options=options
    )

    assert not probe.get("error")
    assert probe["entry_matches"] == normal["entry_signal_matches"]


def _early_close_frame(bar_label=None) -> pd.DataFrame:
    """30-minute XNYS bars with start labels around the 2024-07-03 early close (13:00)."""
    stamps = []
    for day, close in (("2024-07-02", "16:00"), ("2024-07-03", "13:00"), ("2024-07-05", "16:00")):
        stamps += list(pd.date_range(f"{day} 09:30", f"{day} {close}", freq="30min", inclusive="left"))
    rows = [(stamp, "AAA", 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1e6) for i, stamp in enumerate(stamps)]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    frame.attrs.update(timeframe="30m")
    if bar_label:
        frame.attrs["bar_label"] = bar_label
    return frame


@pytest.mark.parametrize("label_in", ["options", "data"])
@pytest.mark.parametrize("expression, expected", [("EndOfDay", 3), ("BarsLeft == 0", 3), ("DateBars == 7", 7)])
def test_probe_places_session_fields_by_the_run_calendar_and_bar_label(label_in, expression, expected):
    """Without the run's calendar the probe saw a full 13-bar session on the early-close day."""
    frame = _early_close_frame("start" if label_in == "data" else None)
    options = {"timeframe": "30m", "calendar": "XNYS"}
    if label_in == "options":
        options["bar_label"] = "start"
    strategy = AdvancedStrategy(name="s", side="long", entry_setup=expression, exit_rule="False",
                                qty_type="shares", quantity=1, entry_time="this_close")
    probe = probe_entry_signal_matches(strategy, frame, max_dates=100, engine_options=options)
    normal = run_backtest([strategy], frame, initial_capital=100_000.0, options=options)
    assert not probe.get("error")
    assert normal["entry_signal_matches"] == expected
    assert probe["entry_matches"] == expected


def test_probe_refuses_unplaceable_session_reads_like_a_run():
    """An intraday calendar without bar_label cannot place EndOfDay: the run refuses, so does the probe."""
    frame = _early_close_frame()
    options = {"timeframe": "30m", "calendar": "XNYS"}
    strategy = AdvancedStrategy(name="s", side="long", entry_setup="EndOfDay", exit_rule="False",
                                qty_type="shares", quantity=1, entry_time="this_close")
    with pytest.raises(ValueError, match="bar_label"):
        run_backtest([strategy], frame, initial_capital=100_000.0, options=options)
    probe = probe_entry_signal_matches(strategy, frame, max_dates=100, engine_options=options)
    assert "bar_label" in (probe.get("error") or "")
