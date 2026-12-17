"""Target mode drift band: target_policy["drift_band"] holds a same-side position whose
quantity is within b * |target| of the target, and trades fully back to the target outside
it. Python loop and Numba kernel agree; a band of 0 or no key changes nothing."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.engine import run as run_module
from photontest.engine.compiler import compile_portfolio
from photontest.engine.core.corpus import target_case
from photontest.engine.core.harness import run_parity
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options
from photontest.pts_parser import parse_pts
from photontest.pts_writer import write_pts
from photontest.target_planning import (
    TargetConstraints,
    TargetPolicy,
    TargetRequest,
    TargetStrategyInput,
    plan_targets,
)


# ---------------------------------------------------------------------------
# the planner (also the live planner)


def _plan(held: float, target: float, *, policy: TargetPolicy, cap: float | None = None,
          price: float = 100.0):
    return plan_targets(
        TargetRequest(
            owner_id="backtest",
            decision_id="d1",
            execution_boundary="next_open",
            session_id="s1",
            strategies=(TargetStrategyInput(name="a", qty_type="shares", raw_targets={"AAA": target}),),
            prices={"AAA": price},
            capital=100_000.0,
            attributed_positions={("a", "AAA"): held} if held else {},
            policy=policy,
            constraints=TargetConstraints(max_symbol_exposure=cap),
        )
    )


def test_planner_policy_default_is_off() -> None:
    assert TargetPolicy().drift_band == 0.0


def test_planner_suppresses_inside_band() -> None:
    plan = _plan(110.0, 100.0, policy=TargetPolicy(drift_band=0.2))
    (adjustment,) = plan.adjustments
    assert adjustment.approved_delta == 0.0
    assert adjustment.reason == "below_target_minimum"
    assert plan.orders == ()


def test_planner_band_edge_is_inside() -> None:
    # |100 - 125| == 0.25 * 100: on the edge counts as inside
    assert _plan(125.0, 100.0, policy=TargetPolicy(drift_band=0.25)).adjustments[0].approved_delta == 0.0
    assert _plan(75.0, 100.0, policy=TargetPolicy(drift_band=0.25)).adjustments[0].approved_delta == 0.0


@pytest.mark.parametrize("held", [130.0, 70.0])
def test_planner_trades_fully_outside_band(held: float) -> None:
    plan = _plan(held, 100.0, policy=TargetPolicy(drift_band=0.2))
    (adjustment,) = plan.adjustments
    assert adjustment.approved_delta == 100.0 - held
    assert adjustment.reason == "planned"


@pytest.mark.parametrize(
    "held, target, cap",
    [
        (110.0, 0.0, None),  # flatten
        (110.0, -100.0, None),  # reversal
        (0.0, 100.0, None),  # opening from flat
        (110.0, 105.0, 0.1),  # cap breach repair: 110 shares > cap 100 shares
    ],
    ids=["flatten", "reversal", "open", "cap_breach"],
)
def test_planner_bypass(held: float, target: float, cap: float | None) -> None:
    banded = _plan(held, target, policy=TargetPolicy(drift_band=10.0), cap=cap)
    plain = _plan(held, target, policy=TargetPolicy(), cap=cap)
    assert banded.adjustments[0].approved_delta != 0.0
    assert banded.adjustments == plain.adjustments
    assert banded.orders == plain.orders


def test_planner_zero_band_equals_default() -> None:
    for held, target in [(110.0, 100.0), (130.0, 100.0), (0.0, 50.0), (-40.0, -45.0)]:
        assert _plan(held, target, policy=TargetPolicy(drift_band=0.0)) == _plan(
            held, target, policy=TargetPolicy())


def test_planner_band_and_deadbands_combine() -> None:
    # outside the band but below the trade-value deadband: the deadband still suppresses
    plan = _plan(130.0, 100.0, policy=TargetPolicy(drift_band=0.2, min_trade_value=5_000.0))
    assert plan.adjustments[0].approved_delta == 0.0
    assert plan.adjustments[0].reason == "below_target_minimum"
    # outside the band and above the weight deadband: trades fully
    plan = _plan(130.0, 100.0, policy=TargetPolicy(drift_band=0.2, min_delta_weight=0.01))
    assert plan.adjustments[0].approved_delta == -30.0
    # inside the band, above both deadbands: the band suppresses
    plan = _plan(115.0, 100.0, policy=TargetPolicy(drift_band=0.2, min_delta_weight=0.001,
                                                   min_trade_value=100.0))
    assert plan.adjustments[0].approved_delta == 0.0


def test_planner_band_reads_quantities_not_price() -> None:
    for price in (1.0, 100.0, 5_000.0):
        assert _plan(110.0, 100.0, policy=TargetPolicy(drift_band=0.2),
                     price=price).adjustments[0].approved_delta == 0.0


# ---------------------------------------------------------------------------
# the engine: Python loop (bar_core off) and Numba kernel (bar_core auto)


def _engine(targets, prices=None, *, qty_type="shares", expr="target", policy=None, bar_core="off",
            extra=None, timing="next_open"):
    n = len(targets)
    close = np.asarray(prices or [100.0] * n, dtype=np.float64)[:, None]
    matrices = {key: close.copy() for key in ("O", "H", "L", "C")}
    matrices["V"] = np.full_like(close, 1_000_000.0)
    matrices["is_in_universe"] = np.ones_like(close, dtype=np.bool_)
    matrices["target"] = np.asarray(targets, dtype=np.float64)[:, None]
    strategy = AdvancedStrategy(
        name="allocator", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr=expr, qty_type=qty_type, entry_time=timing, exit_time=timing,
    )
    options = {"liquidate_on_end": False, "bar_core": bar_core, **(extra or {})}
    if policy is not None:
        options["target_policy"] = policy
    portfolio = compile_portfolio([strategy], matrices, options=dict(options), initial_capital=100_000.0)
    state = run_simulation(portfolio, selector_mode="realtest", options=dict(options))
    assert state.core_path == ("core" if bar_core == "auto" else None), state.core_path
    return state



def _fills(state) -> list[dict]:
    """The owner fill records (each fill also has an account-net record)."""
    return [fill for fill in state.target_state.fills if fill["adjustment_id"] is not None]


def _held(state) -> float:
    return float(sum(fill["signed_quantity"] for fill in _fills(state)))


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_drift_band_suppresses_inside(bar_core: str) -> None:
    # weight 0.10; the price move leaves about 0.109 held (target quantity 91.8 vs 100 held)
    prices = [100.0, 100.0, 110.0, 110.0, 110.0]
    plain = _engine([0] * 5, prices, qty_type="weight", expr="0.1", bar_core=bar_core)
    banded = _engine([0] * 5, prices, qty_type="weight", expr="0.1", bar_core=bar_core,
                     policy={"drift_band": 0.2})
    assert len(_fills(plain)) == 2  # the entry and the trim
    assert len(_fills(banded)) == 1  # the entry only
    assert _held(banded) == 100.0
    assert "below_target_minimum" in {a.reason for a in banded.target_state.adjustments}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_drift_band_trades_full_outside(bar_core: str) -> None:
    # price 130: target quantity about 79 vs 100 held, outside a 0.2 band
    prices = [100.0, 100.0, 130.0, 130.0, 130.0]
    plain = _engine([0] * 5, prices, qty_type="weight", expr="0.1", bar_core=bar_core)
    banded = _engine([0] * 5, prices, qty_type="weight", expr="0.1", bar_core=bar_core,
                     policy={"drift_band": 0.2})
    assert len(_fills(banded)) == 2
    assert _held(banded) == _held(plain) < 100.0
    np.testing.assert_array_equal(banded.equity_curves, plain.equity_curves)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_drift_band_holds_then_trades_back(bar_core: str) -> None:
    targets = [100.0, 100.0, 92.0, 92.0, 70.0, 70.0]
    banded = _engine(targets, bar_core=bar_core, policy={"drift_band": 0.2})
    plain = _engine(targets, bar_core=bar_core)
    assert len(_fills(plain)) == 3
    assert len(_fills(banded)) == 2
    assert _held(banded) == _held(plain) == 70.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(
    "targets, prices, extra, expected",
    [
        ([100.0, 100.0, 0.0, 0.0], None, None, 0.0),
        ([100.0, 100.0, -95.0, -95.0], None, None, -95.0),
        ([100.0, 100.0, 95.0, 95.0], [100.0, 100.0, 120.0, 120.0], {"max_symbol_exposure": 0.105}, 95.0),
    ],
    ids=["flatten", "reversal", "cap_breach"],
)
def test_drift_band_bypass(bar_core, targets, prices, extra, expected) -> None:
    band = 10.0 if expected != 95.0 else 0.2
    banded = _engine(targets, prices, bar_core=bar_core, extra=extra, policy={"drift_band": band})
    plain = _engine(targets, prices, bar_core=bar_core, extra=extra)
    assert _held(banded) == _held(plain) == expected
    assert banded.target_state.fills == plain.target_state.fills


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_drift_band_with_trade_value_deadband(bar_core: str) -> None:
    # 30 shares at 100 = 3,000: outside the band, below the 5,000 deadband, so held
    targets = [100.0, 100.0, 70.0, 70.0]
    state = _engine(targets, bar_core=bar_core, policy={"drift_band": 0.2, "min_trade_value": 5_000.0})
    assert _held(state) == 100.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_drift_band_zero_identical(bar_core: str) -> None:
    targets = [100.0, 100.0, 92.0, 92.0, 70.0, 70.0]
    prices = [100.0, 101.0, 99.0, 104.0, 97.0, 100.0]
    none = _engine(targets, prices, bar_core=bar_core)
    zero = _engine(targets, prices, bar_core=bar_core, policy={"drift_band": 0.0})
    np.testing.assert_array_equal(none.equity_curves, zero.equity_curves)
    np.testing.assert_array_equal(none.shares, zero.shares)
    assert none.trades == zero.trades
    assert none.target_state.fills == zero.target_state.fills
    assert none.target_state.adjustments == zero.target_state.adjustments
    assert len(none.target_state.decisions) == len(zero.target_state.decisions)
    for a, b in zip(none.target_state.decisions, zero.target_state.decisions):
        a, b = dict(a), dict(b)
        a.pop("policy", None), b.pop("policy", None)
        assert a == b


def test_drift_band_loop_equals_kernel_exactly() -> None:
    targets = [100.0, 100.0, 92.0, 92.0, 70.0, 70.0, 82.0, 84.0]
    prices = [100.0, 101.0, 99.0, 104.0, 97.0, 100.0, 103.0, 98.0]
    for policy in ({"drift_band": 0.1}, {"drift_band": 0.3, "min_delta_weight": 0.001}):
        loop = _engine(targets, prices, bar_core="off", policy=policy)
        kernel = _engine(targets, prices, bar_core="auto", policy=policy)
        np.testing.assert_array_equal(loop.equity_curves, kernel.equity_curves)
        np.testing.assert_array_equal(loop.shares, kernel.shares)
        assert loop.trades == kernel.trades
        assert loop.target_state.fills == kernel.target_state.fills
        assert loop.target_state.adjustments == kernel.target_state.adjustments


def _with_band(seed: int, band: float):
    def build():
        strategies, frame, options, capital = target_case(seed, "subset_a")
        options = copy.deepcopy(options)
        options["target_policy"] = {**dict(options.get("target_policy") or {}), "drift_band": band}
        return strategies, frame, options, capital
    return build


@pytest.mark.parametrize("band", [0.1, 0.3])
@pytest.mark.parametrize("seed", range(10))
def test_drift_band_loop_equals_kernel(seed: int, band: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # no rewind splits: seed 5 fails a rewind split on origin/main without a band
        # (an ordinary strategy's scheduled-exit owner key), unrelated to the planner
        report = run_parity(_with_band(seed, band))
    assert report.ok, report.mismatch  # a refusal would also show here as "unsupported: ..."


def test_drift_band_corpus_cases_hold_positions(monkeypatch) -> None:
    """The parity cases above exercise the band: it suppresses more adjustments than the
    deadbands alone across the same seeds."""
    real = run_module.run_simulation
    states = []

    def record(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", record)

    def suppressed(band: float | None) -> int:
        count = 0
        for seed in range(10):
            strategies, frame, options, capital = (
                _with_band(seed, band)() if band is not None else target_case(seed, "subset_a"))
            options = {**options, "bar_core": "off"}
            if band is None and "target_policy" in options:
                options["target_policy"] = {k: v for k, v in options["target_policy"].items()
                                            if k != "drift_band"}
            states.clear()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_module.run_backtest(strategies, frame, capital, options)
            count += sum(a.reason == "below_target_minimum" for a in states[-1].target_state.adjustments)
        return count

    assert suppressed(0.3) > suppressed(None)


# ---------------------------------------------------------------------------
# configuration: refused at config time, PTS round trip


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), "wide", None])
def test_drift_band_refuses_bad_values(bad) -> None:
    with pytest.raises(ValueError, match=r"target_policy'\]\['drift_band'\] must be finite and non-negative"):
        validate_photon_options({"target_policy": {"drift_band": bad}})


def test_drift_band_validates_and_normalizes() -> None:
    normalized = validate_photon_options({"target_policy": {"drift_band": 1, "min_trade_value": 250}})
    assert normalized["target_policy"] == {"drift_band": 1.0, "min_trade_value": 250.0}


def test_drift_band_absent_leaves_options_unchanged() -> None:
    assert "drift_band" not in validate_photon_options({"target_policy": {"min_delta_weight": 0.01}})[
        "target_policy"]
    assert "target_policy" not in validate_photon_options({})


def test_drift_band_pts_round_trip() -> None:
    config = PortfolioConfig(
        name="targets",
        strategies=[StrategyConfig(name="allocator", position_mode="target", entry_setup="", exit_rule="",
                                   qty_type="weight", quantity_expr="0.25", entry_time="next_open",
                                   exit_time="next_open")],
        engine_options={"target_policy": {"drift_band": 0.2, "min_delta_weight": 0.005}},
    )
    text = write_pts(config)
    parsed, notes = parse_pts(text)
    assert not [note for note in notes if note.level == "error"]
    assert "TargetDriftBand: 0.2" in text
    assert parsed["engine_options"]["target_policy"] == {"min_delta_weight": 0.005, "drift_band": 0.2}
