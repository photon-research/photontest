"""EntrySkipEachBar: a daily strategy's resting entry re-checks EntrySkip on every hourly bar it waits.

The formula reads the test (hourly) clock at the previous bar's close, so it never sees the fill bar's own prices;
when it holds, the order is cancelled for the rest of its life. Equal on the Python engine and the Rust core.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.rts_import import import_rts

pytest.importorskip("photon_rust_core")

OPTIONS = {"timeframe": "1h", "selector_mode": "realtest", "qty_round_step": 0, "liquidate_on_end": True,
           "exposure_mode": "weight", "fee_model": "commission", "bars_per_session": 24, "trading_days_per_year": 365}
FILL_HOUR = 10  # AAA's low touches the 95 limit in this hour of day 1


def _frame(ref_drop_hours=()):
    """AAA flat at 100 except a dip to 94 in hour FILL_HOUR of day 1; BBB at 100, 80 at the given day-1 hours."""
    dates = pd.date_range("2025-01-01", periods=24 * 4, freq="h")
    rows = []
    for symbol in ("AAA", "BBB"):
        close = np.full(len(dates), 100.0)
        low = np.full(len(dates), 99.9)
        if symbol == "AAA":
            low[24 + FILL_HOUR] = 94.0
        else:
            for hour in ref_drop_hours:
                close[24 + hour] = 80.0
                low[24 + hour] = 80.0
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) + 0.1
        rows.append(pd.DataFrame({"O": open_, "H": high, "L": np.minimum(low, np.minimum(open_, close)),
                                  "C": close, "V": 1000.0, "date": dates, "symbol": symbol}))
    frame = pd.concat(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1h"
    frame.attrs["bar_label"] = "start"
    return frame


def _dip_buyer(each_bar, entry_skip='Extern("BBB", C) < 90'):
    return AdvancedStrategy(name="DailyDip", side="long", decision_timeframe="1d", qty_type="percent",
                            quantity=0.1, max_positions=1, symbols=["AAA"], entry_setup="C > 0",
                            entry_limit="C * 0.95", exit_rule="BarsHeld >= 1", entry_skip=entry_skip,
                            entry_skip_each_bar=each_bar)


def _entries(frame, strategies):
    """Entry timestamps on both cores (asserting they agree and Rust ran natively)."""
    reference = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "python", "bar_core": "off"})
    result = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    rows = reference if isinstance(reference, list) else [reference]
    portfolio = next(r for r in rows if r.get("strategy_name") == "PORTFOLIO") if len(rows) > 1 else rows[0]
    dates = pd.to_datetime(portfolio["bar_dates"])
    return [dates[int(t["entry_date"])] for r in rows if r.get("strategy_name") != "PORTFOLIO"
            for t in (r.get("trades") or [])]


FILL = pd.Timestamp("2025-01-02") + pd.Timedelta(hours=FILL_HOUR)


def test_control_fills_without_a_brake():
    assert _entries(_frame(), [_dip_buyer(True)]) == [FILL]


def test_brake_on_an_earlier_hour_cancels_the_resting_order():
    # BBB closes at 80 in hour 6 only: the order is cancelled at hour 7 and stays cancelled.
    assert _entries(_frame(ref_drop_hours=(6,)), [_dip_buyer(True)]) == []


def test_without_the_option_entry_skip_reads_the_decision_day():
    # RealTest's rule (and PhotonTest's default): EntrySkip is checked once, on the daily decision context.
    assert _entries(_frame(ref_drop_hours=(6,)), [_dip_buyer(False)]) == [FILL]


def test_the_fill_bar_own_close_is_not_seen():
    # BBB drops in the fill hour itself: the check reads the previous hour's close (100), so the order fills.
    assert _entries(_frame(ref_drop_hours=(FILL_HOUR,)), [_dip_buyer(True)]) == [FILL]
    # One hour earlier, the drop is visible before the fill.
    assert _entries(_frame(ref_drop_hours=(FILL_HOUR - 1,)), [_dip_buyer(True)]) == []


def test_calendar_and_rolling_terms_read_the_hourly_clock():
    # Hour and Highest(H, 24) are hourly values of the previous bar.
    assert _entries(_frame(), [_dip_buyer(True, "Hour >= 5 and Hour <= 6")]) == []
    assert _entries(_frame(), [_dip_buyer(True, "Hour >= 20 and Hour <= 21")]) == [FILL]
    brake = 'Extern("BBB", C / Highest(H, 24) - 1) < -0.1'
    assert _entries(_frame(ref_drop_hours=(6,)), [_dip_buyer(True, brake)]) == []


def test_compiled_python_core_hands_the_strategy_to_the_loop():
    frame = _frame(ref_drop_hours=(6,))
    auto = run_backtest([_dip_buyer(True)], frame, 100000.0, {**OPTIONS, "core": "python"})
    assert not (auto.get("trades") or [])


def test_rts_item_imports_as_a_photon_extension(tmp_path):
    script = tmp_path / "s.rts"
    script.write_text("Settings:\n    BarSize: Hourly\n\nStrategy: A\n    BarSize: Daily\n    Side: Long\n"
                      "    EntrySetup: C > 0\n    EntryLimit: C * 0.95\n    ExitRule: BarsHeld >= 1\n"
                      "    EntrySkip: C < 90\n    EntrySkipEachBar: True\n\n"
                      "Strategy: B\n    Side: Long\n    EntrySetup: C > 0\n    ExitRule: 1\n    EntrySkipEachBar: Maybe\n")
    config, notes = import_rts(str(script))[:2]
    assert config["strategies"][0]["entry_skip_each_bar"] is True
    assert "entry_skip_each_bar" not in config["strategies"][1]
    assert any(n.level == "warning" and n.path == "A.EntrySkipEachBar" for n in notes)
    assert any(n.level == "error" and n.path == "B.EntrySkipEachBar" for n in notes)


def test_indicator_thresholds_agree_across_cores():
    # BBB closes 100, 100, 101 in hours 4-6: MA(C, 3) is 100.3333... right at the threshold, where float32 and
    # float64 indicators would disagree.
    frame = _frame()
    dates = frame.index.get_level_values(0).unique()
    for hour, close in [(4, 100.0), (5, 100.0), (6, 101.0), (7, 90.0), (8, 90.0), (9, 90.0)]:
        frame.loc[(dates[24 + hour], "BBB"), ["O", "H", "L", "C"]] = [close] * 4
    for threshold in ("100.333334", "100.333333"):
        brake = f'Extern("BBB", MA(C, 3)) > {threshold} and Extern("BBB", MA(C, 3)) < 100.5'
        _entries(frame, [_dip_buyer(True, brake)])


def test_a_missing_entry_bar_is_not_checked_on_either_core():
    # AAA has no hour-7 bar; BBB's drop is visible only at hour 6's close, so the hour-7 check never happens and
    # the hour-8 check reads hour 7 (BBB back at 100): the order fills.
    frame = _frame(ref_drop_hours=(6,))
    frame = frame.drop(index=(pd.Timestamp("2025-01-02 07:00"), "AAA"))
    assert _entries(frame, [_dip_buyer(True)]) == [FILL]


def test_managed_configs_keep_the_option():
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION, validate_portfolio_dict

    strategy = {"name": "S", "entry_setup": "C > 0", "exit_rule": "C < 0", "entry_skip": "C < 90",
                "entry_skip_each_bar": True}
    payload = {"name": "P", "schema_version": PORTFOLIO_SCHEMA_VERSION, "strategies": [strategy]}
    _, notes = validate_portfolio_dict(payload, strict=True, source="json")
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(payload)
    assert config.strategies[0].entry_skip_each_bar is True
    assert config.strategies[0].to_dict()["entry_skip_each_bar"] is True
