"""Historical symbol endings: a known delisting settles on its final price bar; an unknown
ending (Q5, owner default 2026-11-16) is held at its last close, not settled."""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.engine.state_digest import state_digest


def _portfolio(*, timeframe="1h", last=3, zero_tail=False, metadata=None):
    dates = pd.date_range("2024-01-02 10:00" if timeframe == "1h" else "2024-01-02", periods=8,
                          freq="h" if timeframe == "1h" else "D")
    close = np.column_stack([100.0 + np.arange(8), 200.0 + np.arange(8)])
    close[last + 1:, 0] = np.nan
    if zero_tail:
        close[last + 1, 0] = 0.0
    mats = {field: close.copy() for field in "OHLC"}
    mats["V"] = np.where(np.isfinite(close), 1000.0, np.nan)
    strategy = AdvancedStrategy(name="held", side="long", symbols=["END"],
        entry_setup="C == 100", entry_time="this_close", exit_rule="False", qty_type="shares", quantity=1)
    opts = {"timeframe": timeframe, "qty_round_step": 0, "liquidate_on_end": False,
            "accounting_audit": True}
    if metadata is not None:
        opts["instrument_metadata_by_symbol"] = metadata
    portfolio = compile_portfolio([strategy], mats, options=opts, initial_capital=10000,
                                  symbols=["END", "CTRL"])
    portfolio.bar_dates = list(dates)
    portfolio.symbols = ["END", "CTRL"]
    return portfolio, opts


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
def test_default_unknown_symbol_end_is_held_at_its_last_close(timeframe):
    # Q5: was settled at its last bar (3, 103.0, end_of_data); the engine cannot know at
    # bar 3 that no later bar comes, so the position stays open at 103.
    portfolio, opts = _portfolio(timeframe=timeframe)
    with pytest.warns(UserWarning, match="data ended early, not a known delisting"):
        state = run_simulation(portfolio, options=dict(opts, bar_core="off"))
    assert state.trades[0] == []
    assert state.active[0, 0]
    assert state.symbol_data_endings == [{"symbol": "END", "last_bar": 3,
        "last_date": str(portfolio.bar_dates[3]), "known_delisting": False,
        "delist_date": None, "delisting_source": None}]
    for result in build_results(state, portfolio):
        assert result["symbol_data_endings"] == state.symbol_data_endings
    np.testing.assert_array_equal(state.equity_curves[:, 0], [10000,10001,10002,10003,10003,10003,10003,10003])


def test_last_bar_entry_is_held_after_an_unknown_ending():
    # Q5: was entered and settled on the same last bar; now it is held at that close.
    portfolio, opts = _portfolio(last=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, options=dict(opts, bar_core="off"))
    assert state.trades[0] == []
    assert state.active[0, 0] and state.entry_bar_idx[0, 0] == 0
    np.testing.assert_array_equal(state.equity_curves[:, 0], [10000] * 8)


def test_last_bar_entry_on_a_known_delisting_settles_once_on_that_close():
    portfolio, opts = _portfolio(last=0, metadata={"END": {"delist_date": "2024-01-02 10:00"}})
    state = run_simulation(portfolio, options=dict(opts, bar_core="off"))
    trade, = state.trades[0]
    assert trade["entry_date"] == trade["exit_date"] == 0
    assert trade["exit_kind"] == "end_of_data"


def test_observed_zero_close_is_still_a_data_error():
    from photontest.engine.driver import NonFiniteCloseViolation
    portfolio, opts = _portfolio(zero_tail=True)
    with pytest.raises(NonFiniteCloseViolation):
        run_simulation(portfolio, options=dict(opts, bar_core="off"))


@pytest.mark.parametrize("seed", range(11))
def test_symbol_end_core_matches_loop_exactly(seed):
    portfolio, opts = _portfolio(timeframe="1d" if seed % 2 else "1h", last=1 + seed % 5)
    opts.update(fee_model="commission", commission_fixed=float(seed % 3),
                slippage_bps=float(seed % 4), rt_source_lifecycle=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loop = run_simulation(portfolio, options=dict(opts, bar_core="off"))
        core = run_simulation(portfolio, options=dict(opts, bar_core="auto"))
    assert core.core_path == "core"
    core.core_path = loop.core_path = None
    assert state_digest(core) == state_digest(loop)
    # Q5: was settled at its last bar (end_of_data); now held at its last close
    last = 1 + seed % 5
    if seed % 2 and 7 - last >= 5:  # 1d: 5 daily rows without a bar close it on the 5th (data_ended)
        assert [(t["exit_date"], t["exit_kind"]) for t in core.trades[0]] == [(last + 5, "data_ended")]
        assert core.trades[0][0]["exit_price"] < 100.0 + last  # at the carried close, after slippage
    else:
        assert core.trades[0] == [] and core.active[0, 0]
        assert core.equity_curves[-1, 0] == loop.equity_curves[last, 0]


@pytest.mark.parametrize("delist_date,known", [("2024-01-02", True), ("2024-01-03", False)])
def test_delisting_evidence_must_back_the_terminal_date(delist_date, known):
    portfolio, opts = _portfolio(metadata={"END": {"delist_date": delist_date, "delisting_source": "exchange.csv"}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = run_simulation(portfolio, options=dict(opts, bar_core="off"))
    assert state.symbol_data_endings[0]["known_delisting"] is known
    assert state.symbol_data_endings[0]["delisting_source"] == "exchange.csv"
    assert any("not a known delisting" in str(w.message) for w in caught) is (not known)


def test_live_stale_tail_is_held_and_not_reported_as_an_ending():
    portfolio, opts = _portfolio()
    # Row 7 is the Orders synthetic bar, following the latest stale real row.
    opts.update(rt_source_lifecycle=True, stale_symbols={str(portfolio.bar_dates[row]): ["END"] for row in range(4, 7)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loop = run_simulation(portfolio, options=dict(opts, bar_core="off", _orders_bar_sink=lambda *_: None))
        core = run_simulation(portfolio, options=dict(opts, bar_core="auto", _orders_bar_sink=lambda *_: None))
    assert core.active[0, 0]
    assert core.trades[0] == []
    assert core.symbol_data_endings == []
    core.core_path = loop.core_path = None
    assert state_digest(core) == state_digest(loop)


def test_funding_missing_per_symbol_perpetual_metadata_is_an_error():
    portfolio, opts = _portfolio(metadata={"END": {"asset_class": "crypto_linear_perp"}})
    with pytest.raises(ValueError, match="funding_rate.*perpetual"):
        run_simulation(portfolio, options=dict(opts, accrue_funding=True, bar_core="off"))


def test_perpetual_metadata_for_an_unused_symbol_does_not_require_funding():
    portfolio, opts = _portfolio(metadata={"GHOST": {"asset_class": "crypto_linear_perp"}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = run_simulation(portfolio, options=dict(opts, accrue_funding=True, bar_core="off"))
    assert state.active[0, 0]  # Q5: was one end_of_data trade; the unknown ending is now held


@pytest.mark.parametrize("family", ["daily", "hourly"])
@pytest.mark.parametrize("seed", range(11))
def test_symbol_end_corpus_parity(family, seed):
    from photontest.engine.core.corpus import symbol_end_case
    from photontest.engine.core.harness import run_parity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: symbol_end_case(seed, family), rewind_splits=3 if seed in (0, 10) else 0)
    assert report.ok, report.mismatch
    assert report.trades >= 3
