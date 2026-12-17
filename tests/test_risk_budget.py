"""B6 risk-budget weights, cheap route (photontest/research/risk_budget.py).

Weights per sleeve come from sleeve-alone daily returns. Row t of the weights holds what is known
after t's close; a decision on the last session of a month takes effect on the next session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research.risk_budget import erc_weights, risk_budget_weights, weight_columns, weights_from_returns

SLEEVES = ["A", "B", "C"]


def _pattern_returns(n=400, scale=(1.0, 1.0, 1.0)):
    # Period-4 patterns: zero mean, orthogonal and equal norm over any 4k consecutive rows.
    base = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=float) * 0.01
    values = np.tile(base, (n // 4 + 1, 1))[:n] * np.asarray(scale)
    return pd.DataFrame(values, index=pd.bdate_range("2020-01-01", periods=n), columns=SLEEVES)


def _correlated_returns(n=700, seed=3):
    rng = np.random.default_rng(seed)
    vol = np.array([0.01, 0.02, 0.015])
    corr = np.array([[1.0, 0.7, 0.2], [0.7, 1.0, -0.3], [0.2, -0.3, 1.0]])
    cov = corr * np.outer(vol, vol)
    values = rng.multivariate_normal(np.zeros(3), cov, size=n)
    return pd.DataFrame(values, index=pd.bdate_range("2020-01-01", periods=n), columns=SLEEVES)


def _decision_rows(weights):
    dates = weights.index
    month = dates.to_period("M")
    return [i for i in range(len(dates) - 1) if month[i] != month[i + 1]]


def test_equal_vol_uncorrelated_gives_one():
    weights = weights_from_returns(_pattern_returns(), window=252, min_window=252)
    assert np.abs(weights[SLEEVES].to_numpy() - 1.0).max() < 1e-9
    assert weights["decision_date"].notna().any()


def test_twice_the_vol_gets_half_the_weight():
    weights = weights_from_returns(_pattern_returns(scale=(1, 1, 2)), window=252, min_window=252, max_change=10)
    last = weights[SLEEVES].iloc[-1]
    assert last["C"] / last["A"] == pytest.approx(0.5, abs=1e-9)
    assert last["A"] == pytest.approx(last["B"], abs=1e-9)
    assert last.mean() == pytest.approx(1.0, abs=1e-12)


def test_correlated_sleeves_have_equal_risk_contributions():
    returns = _correlated_returns()
    weights = weights_from_returns(returns, window=252, min_window=126, max_change=np.inf)
    checked = 0
    for i in _decision_rows(weights):
        block = returns.iloc[max(0, i + 1 - 252): i + 1].to_numpy()
        if len(block) < 126:
            assert np.all(weights[SLEEVES].iloc[i] == 1.0)
            continue
        cov = np.cov(block, rowvar=False)
        w = weights[SLEEVES].iloc[i].to_numpy()
        contributions = w * (cov @ w)
        assert np.ptp(contributions) / contributions.mean() < 1e-8
        assert w.mean() == pytest.approx(1.0, abs=1e-12)
        inverse_vol = 1 / np.sqrt(np.diag(cov))
        inverse_vol /= inverse_vol.mean()
        assert np.abs(w - inverse_vol).max() > 0.02  # the correlations matter: ERC is not inverse vol
        checked += 1
    assert checked >= 10


def test_erc_weights_solver():
    cov = np.array([[1.0, 0.5, 0.0], [0.5, 4.0, -0.8], [0.0, -0.8, 2.25]])
    w = erc_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    contributions = w * (cov @ w)
    assert np.ptp(contributions) < 1e-12


def test_weights_use_only_returns_through_the_row():
    returns = _correlated_returns()
    weights = weights_from_returns(returns)
    for cut in (200, 333, 500):
        changed = returns.copy()
        changed.iloc[cut:] *= 5
        changed.iloc[cut + 3, 1] = np.nan
        other = weights_from_returns(changed)
        pd.testing.assert_frame_equal(weights.iloc[:cut], other.iloc[:cut])
        assert not weights.iloc[cut:].equals(other.iloc[cut:])


def test_cap_moves_with_one_common_factor():
    returns = _correlated_returns()
    capped = weights_from_returns(returns, max_change=0.1)
    free = weights_from_returns(returns, max_change=np.inf)
    values = capped[SLEEVES].to_numpy()
    assert np.abs(np.diff(values, axis=0)).max() <= 0.1 + 1e-12
    assert np.abs(values.mean(axis=1) - 1.0).max() < 1e-12
    first = next(i for i in _decision_rows(capped) if capped["decision_date"].iloc[i] == capped.index[i])
    target = free[SLEEVES].iloc[first].to_numpy()
    gap = np.abs(target - 1.0).max()
    assert gap > 0.1  # the cap binds on the first decision
    alpha = 0.1 / gap
    np.testing.assert_allclose(values[first], 1.0 + alpha * (target - 1.0), atol=1e-12)


def test_before_min_window_weight_is_one_and_dates():
    returns = _correlated_returns()
    weights = weights_from_returns(returns, window=252, min_window=126)
    decisions = _decision_rows(weights)
    first = next(i for i in decisions if i + 1 >= 126)  # rows 0..i give i + 1 returns
    assert np.all(weights[SLEEVES].iloc[:first].to_numpy() == 1.0)
    assert weights["decision_date"].iloc[:first].isna().all()
    assert weights["effective_date"].iloc[:first].isna().all()
    assert weights["decision_date"].iloc[first] == weights.index[first]
    assert weights["effective_date"].iloc[first] == weights.index[first + 1]
    assert weights.index[first].month != weights.index[first + 1].month
    # weights change only on decision rows (the last session of a month)
    steps = np.flatnonzero(np.abs(np.diff(weights[SLEEVES].to_numpy(), axis=0)).max(axis=1) > 0) + 1
    assert set(steps) <= set(decisions)
    later = weights.iloc[first:]
    assert (later["effective_date"] > later["decision_date"]).all()


def test_flat_sleeve_holds_previous_weights():
    returns = _correlated_returns()
    returns.iloc[:300, 2] = 0.0  # sleeve C has not traded yet
    weights = weights_from_returns(returns)
    early = weights.iloc[:300]
    assert np.all(early[SLEEVES].to_numpy() == 1.0)
    assert weights["decision_date"].notna().any()


def test_bad_arguments():
    returns = _correlated_returns(n=50)
    with pytest.raises(ValueError, match="min_window"):
        weights_from_returns(returns, window=20, min_window=30)
    with pytest.raises(ValueError, match="max_change"):
        weights_from_returns(returns, max_change=0)


def test_weight_columns_maps_by_date():
    returns = _correlated_returns(n=300)
    weights = weights_from_returns(returns, window=60, min_window=30)
    dates = pd.bdate_range("2019-12-20", "2021-03-01")
    index = pd.MultiIndex.from_product([dates, ["X", "Y"]], names=["date", "symbol"])
    columns = weight_columns(weights, index)
    assert list(columns.columns) == ["rb_A", "rb_B", "rb_C"]
    assert columns.index.equals(index)
    assert np.all(columns.loc[pd.Timestamp("2019-12-31")].to_numpy() == 1.0)  # before the weights start
    for date in (weights.index[100], weights.index[-1]):
        np.testing.assert_array_equal(columns.loc[(date, "Y")].to_numpy(), weights.loc[date, SLEEVES].to_numpy())
    after = pd.Timestamp("2021-03-01")  # after the last weight row: the last weights stay
    np.testing.assert_array_equal(columns.loc[(after, "X")].to_numpy(), weights[SLEEVES].iloc[-1].to_numpy())
    intraday = pd.MultiIndex.from_tuples([(pd.Timestamp("2020-03-02 10:00"), "X")], names=["date", "symbol"])
    with pytest.raises(ValueError, match="daily"):
        weight_columns(weights, intraday)


# ---------------------------------------------------------------- scripts

DATES = pd.bdate_range("2021-01-04", periods=330)


def _panel(seed=5):
    rng = np.random.default_rng(seed)
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC", "DDD")):
        close = (30.0 + 20 * k) * np.exp(np.cumsum(rng.normal(0.0003, 0.012 * (1 + k), len(DATES))))
        opens = close * np.exp(rng.normal(0, 0.004, len(DATES)))
        frames.append(pd.DataFrame({
            "date": DATES, "symbol": symbol, "O": opens, "C": close,
            "H": np.maximum(opens, close) * 1.005, "L": np.minimum(opens, close) * 0.995,
            "V": np.full(len(DATES), 1e6)}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


BOOK = """Settings:
    DataFile: {data}
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 1000000

Strategy: Fast
    Side: Long
    QtyType: Percent
    Quantity: 20{fast}
    EntrySetup: C > MA(C, 10) and Symbol = $AAA
    ExitRule: C < MA(C, 10)
    EntryTime: NextOpen
    ExitTime: NextOpen

Strategy: Slow
    Side: Long
    QtyType: Percent
    Quantity: 20{fast}
    EntrySetup: C > MA(C, 30) and Symbol = $BBB
    ExitRule: C < MA(C, 30)
    EntryTime: NextOpen
    ExitTime: NextOpen

Strategy: Dip
    Side: Long
    QtyType: Percent
    Quantity: 20{dip}
    EntrySetup: C < MA(C, 5) and Symbol = $CCC
    ExitRule: BarsHeld >= 3
    EntryTime: NextOpen
    ExitTime: NextOpen

Strategy: Short
    Side: Short
    QtyType: Percent
    Quantity: 10
    EntrySetup: C < MA(C, 20) and Symbol = $DDD
    ExitRule: C > MA(C, 20)
    EntryTime: NextOpen
    ExitTime: NextOpen

StatsGroup: Trend
    Using: Fast, Slow

StatsGroup: Hedge
    Using: Short
"""


def _write_book(folder, panel, name="book.rts", fast="", dip=""):
    data = folder / (name.replace(".rts", ".parquet"))
    panel.to_parquet(data)
    path = folder / name
    path.write_text(BOOK.format(data=data, fast=fast, dip=dip))
    return path


def _equity_returns(result):
    row = next(r for r in result.results if r.get("strategy_name") == "PORTFOLIO")
    dates = pd.to_datetime(row["bar_dates"])
    return pd.Series(row["equity_curve"], index=dates).pct_change()


ASK = {"return_portfolio": True}  # the PORTFOLIO row also for a one-strategy run


def test_script_weights_from_sleeve_alone_runs(tmp_path):
    from photontest.rts_variants import run_script

    script = _write_book(tmp_path, _panel())
    weights = risk_budget_weights(script, sleeves=["Trend", "Dip", "Hedge"], hedge=["hedge"],
                                  window=120, min_window=60, workers=1)
    assert list(weights.columns) == ["Trend", "Dip", "decision_date", "effective_date"]
    returns = pd.DataFrame({
        "Trend": _equity_returns(run_script(script, keep=["Fast", "Slow"], engine_options=ASK)),
        "Dip": _equity_returns(run_script(script, keep=["Dip"], engine_options=ASK))})
    expected = weights_from_returns(returns, window=120, min_window=60)
    expected.index = expected.index.as_unit(weights.index.unit)  # bar_dates and equity dates parse to different units
    pd.testing.assert_frame_equal(weights, expected, check_freq=False, check_names=False)
    assert weights["decision_date"].notna().sum() > 100
    assert not np.allclose(weights[["Trend", "Dip"]].to_numpy(), 1.0)


def test_script_sleeve_names(tmp_path):
    script = _write_book(tmp_path, _panel())
    default = risk_budget_weights(script, hedge=["Hedge"], window=120, min_window=60, workers=1)
    assert list(default.columns) == ["Trend", "decision_date", "effective_date"]  # StatsGroups, hedge removed
    with pytest.raises(KeyError, match="Nope"):
        risk_budget_weights(script, sleeves=["Trend", "Nope"], workers=1)
    with pytest.raises(ValueError, match="Fast"):
        risk_budget_weights(script, sleeves=["Trend", "Fast"], workers=1)


def _entry_fills(result, strategy):
    row = next(r for r in result.results if r.get("strategy_name") == strategy)
    return pd.DataFrame([{"bar": int(t["entry_date"]), "shares": abs(t["shares"])} for t in row["trades"]])


FILL_BOOK = """Settings:
    DataFile: {data}
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    AccountSize: 100000000

Strategy: OpenFill
    Side: Long
    QtyType: Shares
    Quantity: 1000 * rb_Dip
    EntrySetup: Symbol = $AAA
    ExitRule: BarsHeld >= 1
    EntryTime: NextOpen
    ExitTime: NextOpen

Strategy: CloseFill
    Side: Long
    QtyType: Shares
    Quantity: 1000 * rb_Dip[1]
    EntrySetup: Symbol = $BBB
    ExitRule: BarsHeld >= 1
    EntryTime: ThisClose
    ExitTime: ThisClose
"""


def _run(script, core, monkeypatch):
    from photontest.engine import run as module
    from photontest.realtest_execution import run_rts

    paths = []
    original = module.run_simulation

    def wrapped(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        paths.append(state.core_path)
        return state
    monkeypatch.setattr(module, "run_simulation", wrapped)
    engine = {"rust": {"core": "rust_only"},
              "loop": {"core": "python", "bar_core": "off"},
              "numba": {"core": "python", "bar_core": "auto"}}[core]
    result = run_rts(script, engine_options=engine)
    if core == "rust":
        assert result.core_path == "rust"
    else:
        assert paths == (["core"] if core == "numba" else [None])
    return result


@pytest.mark.parametrize("core", ["loop", "numba", "rust"])
def test_new_weight_fills_on_the_next_session(tmp_path, monkeypatch, core):
    panel = _panel()
    returns = _correlated_returns(n=len(DATES), seed=9)
    returns.index = DATES
    returns.columns = ["Trend", "Dip", "Other"]
    weights = weights_from_returns(returns, window=60, min_window=30)
    data = tmp_path / "rb.parquet"
    panel.join(weight_columns(weights, panel.index)).to_parquet(data)
    script = tmp_path / "fills.rts"
    script.write_text(FILL_BOOK.format(data=data))
    result = _run(script, core, monkeypatch)
    dip = weights["Dip"].to_numpy()
    effective = sorted({DATES.get_loc(d) for d in weights["effective_date"].dropna()})
    assert len(effective) >= 8
    for strategy in ("OpenFill", "CloseFill"):
        fills = _entry_fills(result, strategy).set_index("bar")["shares"]
        # every fill on bar b uses the weights known at the close of bar b - 1
        expected = 1000 * dip[fills.index - 1].astype(np.float32)
        assert np.abs(fills.to_numpy() - expected).max() <= 1.0, strategy
        hits = [b for b in effective if b in fills.index]
        assert len(hits) >= 4, strategy
        for b in hits:
            if abs(dip[b - 1] - dip[b - 2]) > 0.01:  # the new weight first fills on the effective session
                assert abs(fills[b] - 1000 * dip[b - 1]) <= 1.0
                assert abs(fills[b] - 1000 * dip[b - 2]) > 5.0


def test_weight_of_one_keeps_fixed_sizes(tmp_path):
    from photontest.realtest_execution import run_rts

    panel = _panel()
    plain = run_rts(_write_book(tmp_path, panel, "plain.rts"))
    ones = panel.assign(rb_Trend=1.0, rb_Dip=1.0)
    scaled = run_rts(_write_book(tmp_path, ones, "scaled.rts", fast=" * rb_Trend", dip=" * rb_Dip"))
    for a, b in zip(plain.results, scaled.results):
        assert a["strategy_name"] == b["strategy_name"]
        assert [(t["entry_date"], t["shares"], t["entry_price"]) for t in a["trades"]] == \
               [(t["entry_date"], t["shares"], t["entry_price"]) for t in b["trades"]]
        assert a["equity_curve"] == pytest.approx(b["equity_curve"], rel=0, abs=0)
