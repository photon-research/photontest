"""Trade-level checks for the Rust expression forms used by the example presets."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.selectors import normalize_selector_spec

pytest.importorskip("photon_rust_core")


def _frame(dates, closes):
    index = pd.MultiIndex.from_product([dates, closes], names=["date", "symbol"])
    prices = pd.DataFrame(closes, index=dates).to_numpy().ravel()
    return pd.DataFrame(dict(O=prices, H=prices, L=prices, C=prices, V=1000.), index=index)


def _run(frame, *, options=None, **fields):
    settings = {"core": "rust_only", "liquidate_on_end": True, **(options or {})}
    strategy = AdvancedStrategy(name="Example", side="long", exit_rule="BarsHeld >= 1",
                                qty_type="shares", quantity=1, max_positions=1, **fields)
    result = run_backtest(strategy, frame, options=settings)
    assert result["core_path"] == "rust"
    return [(trade["symbol"], trade["entry_date"]) for trade in result["trades"]]


@pytest.mark.parametrize("source_zone", ["America/New_York", "UTC", None])
def test_explicit_timezone_requires_matching_aware_index(source_zone):
    dates = pd.DatetimeIndex(["2024-03-08 09:30", "2024-03-08 09:35", "2024-03-08 09:40",
                              "2024-03-11 09:30", "2024-03-11 09:35", "2024-03-11 09:40"],
                             tz=source_zone)
    frame = _frame(dates, {"SPY": [100] * len(dates)})
    options = dict(timeframe="5m", bar_label="start", timezone="America/New_York", time_index_guard="off")
    if source_zone in (options["timezone"], None):
        # On this clock BarTime reads the source label. The 09:35 bars trigger the 09:40 opens. A naive index is
        # read as wall times in the declared zone, as on the Python engine (543 row 57(a)).
        assert _run(frame, options=options, entry_setup="BarTime = 935") == [("SPY", 2), ("SPY", 5)]
        if source_zone is None:
            python = run_backtest(AdvancedStrategy(name="Example", side="long", exit_rule="BarsHeld >= 1",
                                                   qty_type="shares", quantity=1, max_positions=1,
                                                   entry_setup="BarTime = 935"),
                                  frame, options={"core": "python", "bar_core": "off", "liquidate_on_end": True,
                                                  **options})
            assert [(trade["symbol"], trade["entry_date"]) for trade in python["trades"]] == [("SPY", 2), ("SPY", 5)]
    else:
        with pytest.raises(RustFallbackRefused, match="timezone.*not supported"):
            _run(frame, options=options, entry_setup="BarTime = 935")


def _extern_frame():
    return _frame(pd.bdate_range("2024-01-02", periods=6),
                  {"IWM": [100] * 6, "SPY": [100, 120, 100, 100, 100, 100]})


@pytest.mark.parametrize("symbol,in_library", [("SPY", False), ("BTCUSDT", True)])
def test_bare_extern_trades_on_the_fixed_symbols_signal(symbol, in_library):
    frame = _extern_frame().rename(index={"SPY": symbol}, level="symbol").sort_index()
    signal = f"Extern({symbol}, C) > 110"
    options = None
    if in_library:
        options = {"library": {"market_signal": signal}, "use_library_data_block": True}
        signal = "market_signal"
    assert _run(frame, options=options, symbols=["IWM"], entry_setup=signal) == [("IWM", 2)]


def test_bare_extern_reports_an_absent_symbol():
    with pytest.raises(RustFallbackRefused, match="(?i)Extern symbol.*MISSING.*absent"):
        _run(_extern_frame(), entry_setup="Extern(MISSING, C) > 110")


def test_bare_extern_on_the_open_requires_a_completed_close():
    options = {"use_prev_bar_for_entries": False}
    with pytest.raises(RustFallbackRefused, match="use_prev_bar_for_entries=False"):
        _run(_extern_frame(), options=options, symbols=["IWM"], entry_setup="Extern(SPY, C) > 110")
    assert _run(_extern_frame(), options=options, symbols=["IWM"],
                entry_setup="Extern(SPY, C[1]) > 110") == [("IWM", 2)]


def test_library_data_block_refuses_its_reserved_aliases():
    frame = _extern_frame().assign(CanTrade=1., CanTrade_like=0.)
    options = {"use_library_data_block": True}
    with pytest.raises(RustFallbackRefused, match="use_library_data_block.*reserved"):
        _run(frame, options=options, symbols=["IWM"], entry_setup="CanTrade_like > 0")


def _ranking_frame():
    dates = pd.bdate_range("2024-01-02", periods=205)
    return _frame(dates, {"AAA": [100] * len(dates), "BBB": [100] * 200 + [120] * 5})


@pytest.mark.parametrize("score", ["C / ma_200 - 1", "C - ma_50"])
def test_setup_score_ranks_using_the_prepared_ma(score):
    assert _run(_ranking_frame(), entry_setup="BarNum = 201", setup_score=score) == [("BBB", 201)]


@pytest.mark.parametrize("shadow", ["column", "library"])
def test_setup_score_respects_ma_shadowing(shadow):
    frame = _ranking_frame()
    options = None
    if shadow == "column":
        frame["ma_50"] = [100., 150.] * 205
    else:
        options = {"library": {"ma_50": "C * If(C > 110, 2, 1)"}}
    assert _run(frame, options=options, entry_setup="BarNum = 201", setup_score="C - ma_50") == [("AAA", 201)]


def test_setup_score_cannot_read_the_unopened_bar():
    with pytest.raises(RustFallbackRefused, match="use_prev_bar_for_entries=False"):
        _run(_ranking_frame(), options={"use_prev_bar_for_entries": False},
             entry_setup="BarNum = 201", setup_score="C - ma_50")


@pytest.mark.parametrize("freeze,decision,jump_row,entry_row", [("09:45", 945, 6, 6), ("09:29", 930, 2, 3)])
def test_selector_freezes_rank_before_later_prices(freeze, decision, jump_row, entry_row):
    dates = pd.date_range("2024-01-02 09:20", periods=9, freq="5min")
    frame = _frame(dates, {"AAA": [101] * len(dates), "BBB": [100] * len(dates)})
    contract = normalize_selector_spec(
        dict(freeze_time=freeze, universe="is_in_universe", eligible="V > 0", score="C", top_n=1),
        scope_id="strategy::example", scope_kind="strategy", path="selector",
    ).to_dict()
    fields = dict(entry_setup=f"SelectedToday & BarTime = {decision}", setup_score="SelectionScore",
                  setup_skip="~EligibleToday", _selector_contract=contract)
    options = dict(timeframe="5m", bar_label="close", time_index_guard="off")
    assert _run(frame, options=options, **fields) == [("AAA", entry_row)]
    frame.loc[(dates[jump_row], "BBB"), ["H", "C"]] = 150
    assert _run(frame, options=options, **fields) == [("AAA", entry_row)]


def test_selector_excludes_missing_scores_at_its_freeze():
    dates = pd.date_range("2024-01-02 09:35", periods=5, freq="5min")
    frame = _frame(dates, {"AAA": [100] * len(dates), "BBB": [100] * len(dates)})
    frame["score_input"] = [1, 2] * len(dates)
    frame.loc[(dates[1], "BBB"), "score_input"] = float("nan")
    contract = normalize_selector_spec(
        dict(freeze_time="09:40", universe="is_in_universe", score="score_input", top_n=1),
        scope_id="strategy::example", scope_kind="strategy", path="selector",
    ).to_dict()
    strategy = AdvancedStrategy(name="PartialScore", side="long", entry_setup="SelectedToday & BarTime = 940",
                                exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1, _selector_contract=contract)
    result = run_backtest(strategy, frame, options=dict(core="rust_only", timeframe="5m", bar_label="close",
                                                        time_index_guard="off", liquidate_on_end=True))
    assert result["core_path"] == "rust"
    assert [(trade["symbol"], trade["entry_date"]) for trade in result["trades"]] == [("AAA", 2)]
    rejected = next(row for row in result["selector_snapshot"]["artifacts"] if row["symbol"] == "BBB")
    assert rejected["exclusion_reason"] == "partial_input"


def test_selector_refuses_an_opening_window_that_finishes_after_the_freeze():
    dates = pd.date_range("2024-01-02 09:35", periods=5, freq="5min")
    frame = _frame(dates, {"AAA": [100, 100, 150, 100, 100]})
    contract = normalize_selector_spec(
        dict(freeze_time="09:35", universe="is_in_universe", score="OpeningReturn(15)", top_n=1),
        scope_id="strategy::example", scope_kind="strategy", path="selector",
    ).to_dict()
    with pytest.raises(RustFallbackRefused, match="selector.*15.*complet"):
        _run(frame, options=dict(timeframe="5m", bar_label="close", time_index_guard="off"),
             entry_setup="SelectedToday", _selector_contract=contract)


def _previous_session_frame():
    dates = pd.DatetimeIndex(["2024-03-08 09:35", "2024-03-08 09:40", "2024-03-08 09:45",
                              "2024-03-11 09:35", "2024-03-11 09:40", "2024-03-11 09:45"],
                             tz="America/New_York")
    return _frame(dates, {"SPY": [100, 100, 120, 100, 100, 100]})


@pytest.mark.parametrize("call", ["Daily(C)", "Daily(C, 1)"])
def test_daily_close_reads_only_the_completed_session(call):
    frame = _previous_session_frame()
    options = dict(timeframe="5m", time_index_guard="off", bar_label="close")
    fields = dict(entry_setup=f"BarTime = 935 & {call} > 110")
    assert _run(frame, options=options, **fields) == [("SPY", 4)]
    frame.loc[frame.index[-1], ["H", "C"]] = 150
    assert _run(frame, options=options, **fields) == [("SPY", 4)]


def test_daily_forming_high_reads_the_session_so_far():
    # Daily(H, 0) is the forming session's high: the bars up to the decision bar, never a later one, as on Python
    dates = _previous_session_frame().index.get_level_values("date").unique()
    frame = _frame(dates, {"SPY": [100, 120, 100, 100, 100, 100]})
    options = dict(timeframe="5m", time_index_guard="off", bar_label="close")
    trades = _run(frame, options=options, entry_setup="Daily(H, 0) > 110")
    strategy = AdvancedStrategy(name="Example", side="long", exit_rule="BarsHeld >= 1", qty_type="shares",
                                quantity=1, max_positions=1, entry_setup="Daily(H, 0) > 110")
    python = run_backtest(strategy, frame, options={**options, "core": "python", "liquidate_on_end": True})
    assert trades == [(trade["symbol"], trade["entry_date"]) for trade in python["trades"]]
    assert trades[0] == ("SPY", 2)  # decided on the 120 bar (row 1), not on the 100 bar before it


@pytest.mark.parametrize("setup,library", [("Extern(SPY, Daily(C)) > 110", {}),
                                           ("Extern(SPY, previous) > 110", {"previous": "Daily(C)"})])
def test_daily_inside_extern_falls_back(setup, library):
    with pytest.raises(RustFallbackRefused, match="Daily"):
        _run(_previous_session_frame(), options=dict(timeframe="5m", time_index_guard="off", library=library),
             entry_setup=setup)


@pytest.mark.parametrize("side,level,hit,extreme", [("long", 110, 112, "H"), ("short", 90, 88, "L")])
def test_this_close_exit_limit_ignores_intrabar_touches(side, level, hit, extreme):
    dates = pd.date_range("2024-01-02 09:35", periods=5, freq="5min")
    frame = _frame(dates, {"SPY": [100, 100, hit, 100, 100]})
    frame.loc[frame.index[1], extreme] = hit
    strategy = AdvancedStrategy(name="CloseLimit", side=side, entry_setup="BarTime = 935",
                                entry_time="next_open", exit_rule="BarTime = 945", exit_time="next_open",
                                exit_limit=str(level), exit_limit_time="this_close", qty_type="shares", quantity=1,
                                commission="C * 0.01")
    options = dict(core="rust_only", timeframe="5m", bar_label="close", time_index_guard="off",
                   fee_model="commission", limit_slip_bps=5, close_slip_bps=20)
    for later in (100, 150):
        frame.loc[frame.index[3], ["H", "C"]] = later
        result = run_backtest(strategy, frame, options=options)
        assert result["core_path"] == "rust"
        trade, = result["trades"]
        assert (trade["entry_date"], trade["exit_date"], trade["exit_kind"]) == (1, 2, "limit")
        assert trade["raw_exit_price"] == pytest.approx(hit)
        assert trade["exit_price"] == pytest.approx(hit * (1 - (1 if side == "long" else -1) * 0.0005))
        assert trade["exit_commission"] == pytest.approx(hit * 0.01)


def test_next_close_exit_limit_runs_on_rust():
    """C17 (W4.5): a NextClose ExitLimit runs on the base clock and equals Python."""
    from photontest.engine.rust.compare import compare_results
    options = dict(timeframe="5m", time_index_guard="off", liquidate_on_end=True)
    strategy = AdvancedStrategy(name="Example", side="long", exit_rule="BarsHeld >= 1", qty_type="shares",
                                quantity=1, max_positions=1, entry_setup="BarTime = 935", exit_limit="C",
                                exit_limit_time="next_close")
    reference = run_backtest(strategy, _previous_session_frame(), options=options)
    candidate = run_backtest(strategy, _previous_session_frame(), options={**options, "core": "rust_only"})
    assert candidate["core_path"] == "rust"
    assert compare_results(reference, candidate, kind="case").passed


@pytest.mark.parametrize("early,expected", [([100, 102, 104], [("ALT", 3)]),
                                             ([100, 102, 100], []), ([100, 100, 100], [])])
def test_ker_reads_only_completed_closes_of_the_extern_symbol(early, expected):
    dates = pd.date_range("2024-01-02", periods=6)
    frame = _frame(dates, {"ALT": [100] * len(dates), "BTC": early + [100, 100, 100]})
    options = {"library": {"regime": "Extern(BTC, KER(2) > 0.75)"}, "use_library_data_block": True}
    for later in (100, 200):
        frame.loc[(dates[3], "BTC"), ["H", "C"]] = later
        assert _run(frame, options=options, symbols=["ALT"], entry_setup="BarNum = 3 & regime") == expected


def test_ker_with_a_formula_source_still_refuses():
    dates = pd.date_range("2024-01-02", periods=6)
    frame = _frame(dates, {"SPY": [100] * len(dates)})
    with pytest.raises(RustFallbackRefused, match="(?i)ker"):
        _run(frame, entry_setup="KER(C * V, 2) > 0.75")
