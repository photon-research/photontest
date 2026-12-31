"""``run_rts(slim_result=True)``: profits and trades alone, with the numbers of the full result."""
import numpy as np
import pandas as pd
import pytest

from photontest import run_rts

pytest.importorskip("photon_rust_core")
RUST = {"core": "rust_only"}
KEYS = {"name", "bar_dates", "realtest_period_profit", "trades", "core_path"}
COSTS = "    Commission: 0.005 * Shares\n    Slippage: 0.0005 * FillPrice\n"
DIP = """Strategy: Dip
    Side: Long
    EntrySetup: C < MA(C, 5)
    EntryLimit: C - 0.3 * ATR(5)
    SetupScore: -ROC(C, 3)
    Quantity: 20
    QtyType: Percent
    MaxPositions: 4
    ExitRule: BarsHeld >= 3
    ExitLimit: FillPrice * 1.03
""" + COSTS
FADE = """Strategy: Fade
    Side: Short
    EntrySetup: C > MA(C, 5)
    Quantity: 10
    QtyType: Percent
    MaxPositions: 3
    ExitRule: BarsHeld >= 2
""" + COSTS


def bars(times, symbols: int, dead: bool = False) -> pd.DataFrame:
    rng, parts = np.random.default_rng(3), []
    for j in range(symbols):
        own = times[:len(times) // 2] if dead and j == 0 else times
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.015, len(own))))
        opened = close * np.exp(rng.normal(0, 0.004, len(own)))
        parts.append(pd.DataFrame({"date": own, "symbol": f"S{j:02d}", "O": opened, "H": np.maximum(opened, close) * 1.01,
                                   "L": np.minimum(opened, close) * 0.99, "C": close, "V": 1e6}))
    return pd.concat(parts).set_index(["date", "symbol"]).sort_index()


DAYS = pd.bdate_range("2022-01-03", periods=250)
MINUTES = pd.DatetimeIndex([day + pd.Timedelta(minutes=575 + 5 * k) for day in DAYS[:15] for k in range(78)])


def run(folder, frame, body, *, bar="Daily", settings="", options=None, **given):
    data, script = folder / "bars.parquet", folder / "book.rts"
    frame.to_parquet(data)
    script.write_text(f"Settings:\n    AccountSize: 100000\n    StartDate: 2022-01-03\n    EndDate: Latest\n    BarSize: {bar}\n"
                      f"{settings}\n{body}")
    return run_rts(script, data=str(data), trial_log=False, engine_options={**RUST, **(options or {})}, **given)


@pytest.mark.parametrize(("frame", "body", "more"), [
    (bars(DAYS, 20), DIP + "\n" + FADE, {}),
    (bars(DAYS, 20), DIP, {}),
    (bars(DAYS, 6, dead=True), DIP + "\n" + FADE, {}),
    (bars(DAYS, 6), DIP + "\n" + FADE, {"options": {"analysis_start": "2022-06-01"}}),
    (bars(MINUTES, 2), DIP + "\n" + FADE, {"bar": "5m"}),
    (bars(DAYS, 3), DIP.replace("C < MA(C, 5)", "C < 0"), {}),
], ids=["daily", "one strategy", "dead symbol", "warm-up", "intraday", "no trade"])
def test_the_slim_result_has_the_numbers_of_the_full_one(tmp_path, frame, body, more) -> None:
    full = run(tmp_path, frame, body, **more)
    slim = run(tmp_path, frame, body, slim_result=True, **more)
    rows = [row for row in full.results if row["strategy_name"] not in ("PORTFOLIO", "UNALLOCATED_CASH")]
    assert slim.tables == {} and slim.core_path == "rust" and len(slim.results) == len(rows)
    for want, got in zip(rows, slim.results):
        assert set(got) == KEYS and got["name"] == want["name"]
        assert list(got["bar_dates"]) == list(want["bar_dates"])
        np.testing.assert_allclose(got["realtest_period_profit"], want["realtest_period_profit"], rtol=1e-12, atol=1e-9)
        trades = pd.DataFrame(got["trades"])
        assert len(trades) == len(want["trades"]) and bool(len(trades)) == ("C < 0" not in body)
        for name in trades if len(trades) else ():
            values = [trade[name] for trade in want["trades"]]
            if trades[name].dtype.kind == "f":
                np.testing.assert_allclose(trades[name], values, rtol=1e-12)
            else:
                assert trades[name].tolist() == values, name


def test_the_try_is_counted_without_a_sharpe(tmp_path) -> None:
    frame, body = bars(DAYS, 3), DIP
    run(tmp_path, frame, body)
    result = run_rts(tmp_path / "book.rts", data=str(tmp_path / "bars.parquet"), engine_options=RUST, slim_result=True,
                     trial_log=tmp_path / "tries.jsonl")
    assert (result.trial_log["n_trials"], result.trial_log["n_sharpes"], result.trial_log["sharpe"]) == (1, 0, None)


@pytest.mark.parametrize(("body", "settings", "given", "said"), [
    (DIP + "\nResults:\n    Mine: S.NetPct\n", "", {}, "asks for in Results"),
    (DIP, "    SaveTradesAs: trades.csv\n", {}, "asks for in SaveTradesAs"),
    (DIP, "    TaxRates: 20\n", {}, "asks for in TaxRates"),
    (DIP, "", {"mode": "optimize"}, "mode='optimize'"),
    (DIP, "", {"include_pnl_attribution": True}, "include_pnl_attribution"),
    (DIP, "", {"options": {"core": "python"}}, "Rust core alone"),
], ids=["Results", "export", "tax", "optimize", "attribution", "Python core"])
def test_what_it_cannot_give_is_refused_in_one_sentence(tmp_path, body, settings, given, said) -> None:
    with pytest.raises(ValueError, match="slim_result") as refused:
        run(tmp_path, bars(DAYS, 2), body, settings=settings, slim_result=True, **given)
    assert said in str(refused.value) and "\n" not in str(refused.value)
