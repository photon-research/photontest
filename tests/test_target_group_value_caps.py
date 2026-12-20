"""Audit row 46.4: StatsGroup value caps over target (DynamicSizing) members. RealTest's DynamicSizing takes "any of the
usual capacity constraints except for those that constrain position counts": a group MaxSymbolExposure, MinFreeCash
and a value formula cap (MaxGrossExp, MaxNetExp, MinNetExp) clip a target leg at its fill, on Python (hand-computed
quantities) and on Rust exactly as on Python. Count caps and caps over target and ordinary members stay refused."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from tests.test_rust_core_target import BASE, _assert_strict, _orders, _panel, _python, _rows, _target

pytest.importorskip("photon_rust_core")

RT = {**BASE, "selector_mode": "realtest"}


def _flat(bars=6, symbols=("AAA", "BBB")):
    frame = _panel(symbols, bars=bars)
    frame[["O", "H", "L", "C"]] = 100.0
    return frame


def _group(**caps):
    return {**RT, "commission_fixed": 0.0, "stats_groups": [{"name": "g", "strategies": ["t0"], **caps}]}


def _fills(result):
    row = next(row for row in _rows(result) if row.get("target"))
    return [(f["bar_index"], f["symbol"], f["signed_quantity"]) for f in row["target"]["fills"]]


def _clips(result):
    row = next(row for row in _rows(result) if row.get("target"))
    return [a["execution_reason"] for a in row["target"]["adjustments"] if a.get("execution_reason")]


# Hand checks (flat prices of 100, no costs, 100,000 capital, a target of 100 AAA shares each bar):
# MaxSymbolExposure 5%: 5,000 of AAA = 50 shares at the first fill; the held 50 then sits at the limit, so later
# decisions add nothing. MinFreeCash 95,000: 5,000 may be spent = 50 shares. A MaxGrossExp formula of 5% reads its
# value on the decision close's book before the first NextOpen fill (no cap before it would buy all 100).
@pytest.mark.parametrize("caps,reason", [({"max_symbol_exposure": 0.05}, "max_symbol_exposure"),
                                         ({"min_free_cash": 95_000.0}, "min_free_cash"),
                                         ({"max_gross_exposure": "0.1 / 2"}, "max_gross_exposure")],
                         ids=["symbol", "free_cash", "gross_formula"])
def test_group_value_cap_clips_a_target_leg(caps, reason):
    strategy = _target("t0", "100", symbols=["AAA"])
    reference = _python([strategy], _flat(), 100_000.0, _group(**caps))
    assert _fills(reference)[:1] == [(1, "AAA", 50.0)]
    assert sum(q for _, _, q in _fills(reference)[:-1]) == 50.0  # the last fill is the end-of-test liquidation
    assert _clips(reference)[0] == reason
    _assert_strict([strategy], _flat(), 100_000.0, _group(**caps))


def test_group_value_caps_without_a_binding_leave_the_result_unchanged():
    strategy = _target("t0", "100", symbols=["AAA"])
    free = _python([strategy], _flat(), 100_000.0, {**RT, "commission_fixed": 0.0})
    capped = _python([strategy], _flat(), 100_000.0, _group(max_symbol_exposure=0.5, min_free_cash=10_000.0,
                                                            max_net_exposure="1 / 2"))
    assert _fills(free) == _fills(capped) and _fills(free)[0] == (1, "AAA", 100.0)


SHAPES = {
    "symbol_two_members": ({"max_symbol_exposure": 0.12}, ["t0", "t1"]),
    "free_cash_two_members": ({"min_free_cash": 40_000.0}, ["t0", "t1"]),
    "symbol_and_free_cash": ({"max_symbol_exposure": 0.2, "min_free_cash": 60_000.0}, ["t0"]),
    "gross_formula": ({"max_gross_exposure": "IIF(Extern(@Combined, Cash) > 60000, 0.45, 0.35)"}, ["t0", "t1"]),
    "net_band_formulas": ({"max_net_exposure": "0.2 + 0.05", "min_net_exposure": "0 - 0.1"}, ["t0", "t1"]),
    "formula_and_static": ({"max_gross_exposure": "0.6 * 1", "max_symbol_exposure": 0.15}, ["t0", "t1"]),
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("unit", ["shares", "weight"])
def test_group_value_caps_over_targets_on_rust(shape, unit):
    caps, members = SHAPES[shape]
    if unit == "weight":
        strategies = [_target("t0", "If(C > C[2], 0.3, -0.2)", "weight"), _target("t1", "If(C > C[1], 0.25, 0.1)", "weight")]
    else:
        strategies = [_target("t0", "If(C > C[2], 400, -300)"), _target("t1", "If(C > C[1], 250, 100)")]
    options = {**RT, "stats_groups": [{"name": "g", "strategies": members, **caps}]}
    reference, _ = _assert_strict(strategies, _panel(), 100_000.0, options)
    free = _python(strategies, _panel(), 100_000.0, RT)
    assert _rows(reference)[0]["equity_curve"] != _rows(free)[0]["equity_curve"]  # the cap binds


@pytest.mark.parametrize("caps", [{"max_symbol_exposure": 0.12, "min_free_cash": 40_000.0},
                                  {"max_gross_exposure": "IIF(Extern(@Combined, Cash) > 60000, 0.45, 0.35)"}], ids=["bounded", "formula"])
def test_group_value_caps_over_targets_beside_an_ordinary_sleeve(caps):
    strategies = [_target("t0", "If(C > C[2], 400, -300)"), _target("t1", "If(C > C[1], 250, 100)"), _orders("o0")]
    _assert_strict(strategies, _panel(), 100_000.0, {**RT, "stats_groups": [{"name": "g", "strategies": ["t0", "t1"], **caps}]})


@pytest.mark.parametrize("caps,text", [
    ({"max_positions": "1 + 1"}, "max_positions formula does not support target/DynamicSizing"),
    ({"max_net_invested": 5_000.0}, "max_net_invested does not support target/DynamicSizing"),
])
def test_count_and_other_bounded_caps_stay_refused(caps, text):
    with pytest.raises(ValueError, match=text):
        run_backtest([_target("t0")], _panel(), 100_000.0, {**_group(**caps), "core": "python"})


@pytest.mark.parametrize("caps", [{"max_symbol_exposure": 0.1}, {"min_free_cash": 1_000.0},
                                  {"max_gross_exposure": "0.5 * 1"}])
def test_value_caps_over_target_and_ordinary_members_stay_refused(caps):
    options = {**RT, "stats_groups": [{"name": "g", "strategies": ["t0", "o0"], **caps}]}
    with pytest.raises(ValueError, match="beside ordinary members"):
        run_backtest([_target("t0"), _orders("o0")], _panel(), 100_000.0, {**options, "core": "python"})


def test_free_cash_with_separate_cash_stays_refused():
    with pytest.raises(ValueError, match="separate strategy cash"):
        run_backtest([_target("t0")], _panel(), 100_000.0,
                     {**_group(min_free_cash=1_000.0), "shared_cash": False, "core": "python"})

