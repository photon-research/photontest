"""A frame of one symbol, indexed by date only, as ``pt.load_yfinance("SPY")`` gives it: the simplest way to run a backtest."""
import numpy as np
import pandas as pd
import pytest

import photontest as pt

pytest.importorskip("photon_rust_core")


def bars(index) -> pd.DataFrame:
    close = 100 * np.exp(np.random.default_rng(7).normal(0.0005, 0.02, len(index)).cumsum())
    return pd.DataFrame({"O": close * 0.999, "H": close * 1.01, "L": close * 0.99, "C": close, "V": 1e6}, index=index)


DAYS = pd.bdate_range("2022-01-03", periods=300, name="Date")
HOURS = pd.DatetimeIndex([day + pd.Timedelta(hours=hour, minutes=30) for day in DAYS[:60] for hour in range(9, 16)]).tz_localize("America/New_York")
FRAMES = {
    "a symbol column": (bars(DAYS).assign(symbol="AAPL"), "AAPL", {}),
    "no symbol": (bars(DAYS), "SINGLE", {}),
    "an index without a name": (bars(DAYS.rename(None)).assign(symbol="AAPL"), "AAPL", {}),
    "long column names": (bars(DAYS).rename(columns={"O": "Open", "H": "High", "L": "Low", "C": "Close", "V": "Volume"}), "SINGLE", {}),
    "no volume": (bars(DAYS).drop(columns="V"), "SINGLE", {}),
    "hourly bars": (bars(HOURS).assign(symbol="AAPL"), "AAPL", {"timeframe": "1h"}),
}


def run(frame, core, options):
    strategy = pt.AdvancedStrategy(name="trend", side="long", entry_setup="C > MA(C, 20)", exit_rule="C < MA(C, 20)",
                                   entry_time="next_open", exit_time="next_open", qty_type="percent", quantity=1.0, max_positions=1)
    return pt.run_backtest(strategy, frame, initial_capital=100_000, options={"core": core, **options})


@pytest.mark.parametrize("name", FRAMES)
def test_both_engines_run_it_as_the_frame_of_date_and_symbol(name):
    frame, symbol, options = FRAMES[name]
    given = frame.copy()
    rust, python = run(frame, "rust_only", options), run(frame, "python", options)
    pd.testing.assert_frame_equal(frame, given)  # the caller's own frame stays as it is
    assert rust["core_path"] == "rust" and {trade["symbol"] for trade in rust["trades"]} == {symbol} and len(rust["trades"]) > 3
    long = frame.rename(columns={"Open": "O", "High": "H", "Low": "L", "Close": "C", "Volume": "V"}).assign(symbol=symbol)
    long = long.assign(V=long.get("V", 0.0)).rename_axis("date").set_index("symbol", append=True)
    for other in (python, run(long, "rust_only", options)):
        assert [(trade["entry_date"], trade["exit_date"], trade["shares"]) for trade in rust["trades"]] == [
            (trade["entry_date"], trade["exit_date"], trade["shares"]) for trade in other["trades"]]
        np.testing.assert_allclose(rust["equity_curve"], other["equity_curve"])


def test_a_missing_price_column_is_named():
    with pytest.raises(ValueError, match="Missing required column 'H'"):
        run(bars(DAYS).drop(columns="H"), "rust_only", {})


def test_its_report_takes_the_same_frame(tmp_path):
    frame = bars(DAYS).assign(symbol="SPY")
    files = pt.write_report(run(frame, "rust_only", {}), tmp_path, data=frame)
    assert "SPY, bought and held" in open(files["report"], encoding="utf-8").read()
