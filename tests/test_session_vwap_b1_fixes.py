"""601 batch-1 review fixes on the engine side (both cores): SessionVWAP, SessionHigh and SessionLow fold in the bar's
own high, low, close and volume, so an order filled at that bar's open may not read them (1); a data column named
SessionVWAP stays the user's data (2); the this_close warning reads the run's own timeframe and coerced strategies
(9); SessionVWAP used only inside a rolling helper is still built (10)."""

import warnings

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_session_calendar_features import vwap_frame

CORES = ["python", "rust"]
MINUTE = {"timeframe": "1m", "bars_per_session": 4, "time_index_guard": "off"}


def _strategy(entry_setup="C > 0", **fields):
    return AdvancedStrategy(name="s", side="long", entry_setup=entry_setup, exit_rule="bars_held >= 1",
                            max_positions=2, qty_type="shares", quantity=1, **fields)


def _run(strategy, core, frame=None, **options):
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    return run_backtest(strategy, vwap_frame() if frame is None else frame, 10000.0,
                        {**MINUTE, "core": core, **options})


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("name", ["SessionVWAP", "SessionHigh", "SessionLow"])
def test_a_same_bar_open_entry_may_not_read_a_session_to_date_value(core, name):
    with pytest.raises(ValueError, match="look-ahead"):
        _run(_strategy(f"O < {name} + 100"), core, use_prev_bar_for_entries=False)


@pytest.mark.parametrize("core", CORES)
def test_fill_bar_sizing_may_not_read_session_vwap(core):
    with pytest.raises(ValueError, match="fill_bar"):
        _run(_strategy(quantity_expr="1000 / SessionVWAP"), core, entry_quantity_expr_timing="fill_bar")


@pytest.mark.parametrize("core", CORES)
def test_the_previous_bars_session_vwap_is_allowed_on_a_same_bar_entry(core):
    res = _run(_strategy("SessionVWAP[1] > 0"), core, use_prev_bar_for_entries=False)
    assert res["trades"]


@pytest.mark.parametrize("core", CORES)
def test_a_data_column_named_session_vwap_stays_the_users_data(core):
    frame = vwap_frame()
    frame["SessionVWAP"] = 100.0  # the computed VWAP is 10 to 31
    res = _run(_strategy("SessionVWAP > 99"), core, frame=frame)
    assert {t["symbol"] for t in res["trades"]} == {"A", "B"}


@pytest.mark.parametrize("core", CORES)
def test_session_vwap_only_inside_correl_is_still_built(core):
    res = _run(_strategy("Correl(C, SessionVWAP, 2) > -2"), core)
    assert isinstance(res["trades"], list)


def _this_close_warnings(strategies, frame, options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_backtest(strategies, frame, 10000.0, options)
    return [w for w in caught if "this_close" in str(w.message) and "intraday clock" in str(w.message)]


def test_the_this_close_warning_reads_the_frames_timeframe():
    frame = vwap_frame()
    frame.attrs["timeframe"] = "1m"  # no timeframe option
    strategy = _strategy()
    strategy.exit_time = "this_close"
    assert len(_this_close_warnings(strategy, frame, {"bars_per_session": 4, "time_index_guard": "off"})) == 1


def test_the_this_close_warning_reads_a_dict_strategy():
    strategy = {"name": "d", "side": "long", "entry_setup": "C > 0", "exit_rule": "bars_held >= 1",
                "max_positions": 1, "qty_type": "shares", "quantity": 1, "exit_time": "this_close"}
    assert len(_this_close_warnings(strategy, vwap_frame(), dict(MINUTE))) == 1


# fix round 2, item 4: a rolling helper reading a supplied SessionHigh column keeps reading it (the computed session
# high never moves opposite to C over two bars, the supplied -C always does)
def test_a_helper_reading_a_supplied_session_high_keeps_the_users_column():
    frame = vwap_frame()
    frame["SessionHigh"] = -frame["C"]
    res = _run(_strategy("Correl(C, SessionHigh, 2) < -0.9"), "python", frame=frame)
    assert res["trades"]
