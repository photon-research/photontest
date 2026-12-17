"""B15: dividend cash from price bases (``dividend_cash``) and the ``Settings: Dividends: True`` switch.

Engine ex-date timing (read from the three cores: ``driver.py`` "G.2: process dividends", Numba
``_dividend_charge``, Rust ``spec.dividend_node``): the cash moves on the ex-date bar itself, at bar
start, for the position held into that bar (after the prior close). A long receives
shares x dividend, a short pays it; the trade carries it in ``dividends``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.dividends import dividend_cash
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts
from photontest.rts_import import import_rts

DATES = pd.bdate_range("2024-01-02", periods=20)


def _series(values, symbol="AAA"):
    index = pd.MultiIndex.from_product([DATES[:len(values)], [symbol]], names=["date", "symbol"])
    return pd.Series(np.asarray(values, dtype=float), index=index)


def _prices():
    """Raw 100; $1.00 dividend on day 5 (raw 99 after); 2:1 split on day 10; $0.50 dividend on day 15."""
    raw = np.r_[[100.0] * 5, [99.0] * 5, [49.5] * 5, [49.0] * 5]
    split_factor = np.r_[[2.0] * 10, [1.0] * 10]          # future splits after day t
    split = raw / split_factor
    # dividend factors of the later ex-dates, per split-adjusted share: 0.50 on day 5, 0.50 on day 15
    div_factor = np.ones(20)
    div_factor[:5] *= 1 - 0.50 / split[4]
    div_factor[:15] *= 1 - 0.50 / split[14]
    total_return = split * div_factor
    return _series(raw), _series(split), _series(total_return)


def test_split_and_two_dividends():
    raw, split, total_return = _prices()
    out = dividend_cash(split, total_return)
    expected = np.zeros(20)
    expected[[5, 15]] = 0.50
    np.testing.assert_allclose(out["dividend"].to_numpy(), expected, rtol=0, atol=1e-9)
    assert not out["dividend_known"].iloc[0] and out["dividend_known"].iloc[1:].all()
    # two vendors with equal raws give the same cash
    two = dividend_cash(split, total_return, raw_close=raw, tr_raw_close=raw)
    np.testing.assert_allclose(two["dividend"].to_numpy(), expected, rtol=0, atol=1e-9)
    assert two["dividend_known"].iloc[1:].all()


def test_two_vendor_guard():
    raw, split, total_return = _prices()
    other = raw.copy()
    other.iloc[5] *= 1.02                                    # the total-return vendor's raw is 2% off on the ex-date
    tr = total_return.copy()
    tr.iloc[5] *= 1.02                                       # its adjusted close moves with its raw
    out = dividend_cash(split, tr, raw_close=raw, tr_raw_close=other)
    assert out["dividend"].iloc[5] == 0.0 and not out["dividend_known"].iloc[5]
    assert out["dividend"].iloc[15] == pytest.approx(0.50, abs=1e-9)
    with pytest.raises(ValueError, match="both"):
        dividend_cash(split, total_return, raw_close=raw)


def _special(ex_close_scale=1.0):
    """A 20% special on day 8 of a flat 50 stock (cash 10.00); the ex-date close can be moved alone."""
    split = np.full(20, 50.0)
    split[8:] = 40.0
    factor = np.where(np.arange(20) < 8, 0.80, 1.0)
    total_return = split * factor
    split[8] *= ex_close_scale
    total_return[8] *= ex_close_scale                       # the adjustment step itself stays the same
    return _series(split), _series(total_return)


def test_special_unresolved():
    split, total_return = _special()
    out = dividend_cash(split, total_return)
    assert out["dividend"].iloc[8] == 0.0 and not out["dividend_known"].iloc[8]
    assert out["dividend_yield"].iloc[8] == pytest.approx(0.20, abs=1e-12)
    explicit = pd.Series([10.0], index=split.index[[8]])
    given = dividend_cash(split, total_return, explicit_amounts=explicit)
    assert given["dividend"].iloc[8] == 10.0 and given["dividend_known"].iloc[8]
    assert given["dividend"].drop(split.index[8]).eq(0).all()


@pytest.mark.parametrize("scale", [0.5, 1.3])
def test_ex_date_close_does_not_change_cash(scale):
    """C5: changing the ex-date close with the adjustment event fixed leaves the dividend cash unchanged."""
    raw, split, total_return = _prices()
    base = dividend_cash(split, total_return)
    split2, tr2 = split.copy(), total_return.copy()
    split2.iloc[5] *= scale
    tr2.iloc[5] *= scale
    moved = dividend_cash(split2, tr2)
    assert moved["dividend"].iloc[5] == pytest.approx(base["dividend"].iloc[5], abs=1e-12)
    for explicit in (None, pd.Series([10.0], index=_special()[0].index[[8]])):
        fixed = dividend_cash(*_special(), explicit_amounts=explicit)
        shifted = dividend_cash(*_special(scale), explicit_amounts=explicit)
        assert shifted["dividend"].iloc[8] == fixed["dividend"].iloc[8]
        assert shifted["dividend_known"].iloc[8] == fixed["dividend_known"].iloc[8]


def test_rounding_noise_and_symbols():
    raw, split, total_return = _prices()
    noisy = (total_return + 0.00004 * np.sin(np.arange(20))).round(4)
    two = pd.concat([split, split.rename(lambda s: "BBB", level=1)]).sort_index()
    out = dividend_cash(two, pd.concat([noisy, noisy.rename(lambda s: "BBB", level=1)]).sort_index())
    for symbol in ("AAA", "BBB"):
        cash = out["dividend"].xs(symbol, level="symbol").to_numpy()
        assert np.count_nonzero(cash) == 2
        np.testing.assert_allclose(cash[[5, 15]], 0.50, atol=2e-4)


# --- Settings: Dividends: True --------------------------------------------------------------------

EX_DATES = (8, 14)


def _book(tmp_path, *, setting="    Dividends: True\n", column=True, side="Long"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=25)
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    frame = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}, index=index)
    if column:
        frame["dividend"] = 0.0
        frame.iloc[list(EX_DATES), frame.columns.get_loc("dividend")] = 0.50
    data = tmp_path / "bars.parquet"
    frame.to_parquet(data)
    script = tmp_path / "div.rts"
    script.write_text(f"""Settings:
    DataFile: {data}
    AccountSize: 100000
{setting}
Strategy: Hold
    Side: {side}
    EntrySetup: BarNum = 3
    ExitRule: BarsHeld >= 18
    Quantity: 100
""")
    return script


CORES = {"python": {"core": "python", "bar_core": "off"}, "numba": {"core": "python", "bar_core": "auto"},
         "rust": {"core": "rust_only"}}


def _hold(result):
    row = next(r for r in result.results if r.get("strategy_name") == "Hold")
    return row, row["trades"]


def _run_on(core, script):
    """One run on the named core; Rust must run (``rust_only`` raises otherwise), Numba must run the bars."""
    options = dict(CORES[core])
    timing = script.parent / "timing.json"
    if core == "numba":
        options["phase_timing_path"] = str(timing)
    result = run_rts(script, engine_options=options)
    if core == "rust":
        assert result.core_path == "rust"
    if core == "numba":
        records = json.loads(timing.read_text())["records"]
        paths = [r["metadata"]["core_path"] for r in records if r["phase"] == "simulation_path"]
        assert paths and set(paths) == {"core"}, paths
    return result


@pytest.mark.parametrize("side,sign", [("Long", 1.0), ("Short", -1.0)])
@pytest.mark.parametrize("core", sorted(CORES))
def test_dividends_setting(tmp_path, core, side, sign):
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    paid = _run_on(core, _book(tmp_path / "a", side=side))
    plain = _run_on(core, _book(tmp_path / "b", side=side, setting=""))
    row, trades = _hold(paid)
    _, plain_trades = _hold(plain)
    assert len(trades) == 1 and len(plain_trades) == 1
    # 100 shares x 0.50 on each of the two ex-dates: +50 each for a long, -50 each for a short
    assert trades[0]["dividends"] == pytest.approx(sign * 100.0, abs=1e-9)
    assert trades[0]["pnl"] - plain_trades[0]["pnl"] == pytest.approx(sign * 100.0, abs=1e-9)
    equity = np.asarray(row["portfolio_equity_curve"], dtype=float)
    plain_equity = np.asarray(_hold(plain)[0]["portfolio_equity_curve"], dtype=float)
    step = np.diff(equity - plain_equity, prepend=0.0)
    np.testing.assert_allclose(step[list(EX_DATES)], sign * 50.0, atol=1e-9)
    assert np.count_nonzero(np.abs(step) > 1e-9) == 2


def test_dividends_setting_same_on_all_cores(tmp_path):
    pytest.importorskip("photon_rust_core")
    runs = [_run_on(core, _book(tmp_path / core)) for core in CORES]
    trades = [_hold(r)[1] for r in runs]
    equity = [np.asarray(_hold(r)[0]["portfolio_equity_curve"], dtype=float) for r in runs]
    for other_trades, other_equity in zip(trades[1:], equity[1:]):
        assert [(t["pnl"], t["dividends"]) for t in other_trades] == [(t["pnl"], t["dividends"]) for t in trades[0]]
        np.testing.assert_array_equal(other_equity, equity[0])


def test_dividends_setting_maps_option(tmp_path):
    config, notes = import_rts(_book(tmp_path), read_bars=False)
    assert config["engine_options"]["corporate_action_policy"] == "separate_actions"
    assert any(n.level == "info" and "PhotonTest extension" in n.message for n in notes
               if n.path == "_portfolio.settings.Dividends")
    config, notes = import_rts(_book(tmp_path / "off", setting="    Dividends: False\n"), read_bars=False)
    assert "corporate_action_policy" not in config["engine_options"]
    _config, notes = import_rts(_book(tmp_path / "bad", setting="    Dividends: Maybe\n"), read_bars=False)
    assert any(n.level == "error" and n.path == "_portfolio.settings.Dividends" for n in notes)


def test_dividends_setting_missing_column(tmp_path):
    script = _book(tmp_path, column=False)
    diagnostics = check_rts(script)
    assert any(d.severity == "error" and d.code == "data.dividend" for d in diagnostics), diagnostics
    assert not [d for d in check_rts(_book(tmp_path / "ok")) if d.severity == "error"]


def test_dividends_setting_conflict(tmp_path):
    script = _book(tmp_path)
    with pytest.raises(ValueError, match="corporate_action_policy"):
        run_rts(script, engine_options={"core": "python", "corporate_action_policy": "none"})
    # the same meaning given both ways is fine
    run_rts(script, engine_options={"core": "python", "bar_core": "off", "corporate_action_policy": "separate_actions"})


def test_no_setting_unchanged(tmp_path):
    """A dividend column alone moves no cash, and an omitted setting injects no option."""
    with_column = run_rts(_book(tmp_path / "a", setting=""), engine_options={"core": "python", "bar_core": "off"})
    without = run_rts(_book(tmp_path / "b", setting="", column=False),
                      engine_options={"core": "python", "bar_core": "off"})
    row, trades = _hold(with_column)
    assert trades[0]["pnl"] == _hold(without)[1][0]["pnl"] and not trades[0].get("dividends")
    np.testing.assert_array_equal(row["portfolio_equity_curve"], _hold(without)[0]["portfolio_equity_curve"])
    config, notes = import_rts(_book(tmp_path / "c", setting=""), read_bars=False)
    assert "corporate_action_policy" not in config["engine_options"]
    assert not [n for n in notes if "Dividends" in n.path]
