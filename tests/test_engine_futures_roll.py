"""P4-B3: futures roll cost — a bar-start cash flow on held positions (mirrors dividends/funding).

Opt-in by the presence of a non-zero `futures_roll_cost` (D,N) matrix in mats. A roll never re-bases
the position (shares / fill_price / fill_price_exec unchanged); the signed cost
`-(front-back)*shares*side` hits cash. Absent/all-zero matrix => byte-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.futures_identity import PreparedRollCosts, attach_prepared_roll_costs


def _strat(side="long", tracker=False, qty=100.0):
    class _S:
        pass
    s = _S()
    s.name = "f"
    s.side = side
    s.max_positions = 5
    s.qty_type = "shares"
    s.quantity = qty
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"            # hold to EOD
    s.is_tracker = tracker
    return s


def _mats(d=12, n=1, signal_bar=0):
    C = np.tile(np.array([100.0 + i for i in range(d)], dtype=np.float64).reshape(d, 1), (1, n))
    entry = np.zeros((d, n), dtype=bool)
    entry[signal_bar, :] = True
    return {"O": C.copy(), "H": C + 0.5, "L": C - 0.5, "C": C.copy(),
            "V": np.full((d, n), 1e9, dtype=np.float64),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry}, d, n


def _run(*, side="long", roll=None, attribute=False, tracker=False, d=12, n=1):
    mats, d, n = _mats(d=d, n=n)
    if roll is not None:
        mats["futures_roll_cost"] = np.asarray(roll, dtype=np.float64).reshape(d, n)
        mats["roll_cost_policy"] = "apply"
        mats["roll_cost_source"] = "supplied_test_matrix"
    strat = _strat(side=side, tracker=tracker)
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    opts = {"liquidate_on_end": True, "attribute_roll_per_trade": attribute}
    return run_simulation(p, selector_mode="realtest", options=opts)


def test_attached_supplied_basis_preserves_legacy_long_short_signs():
    roll = np.zeros((12, 1), dtype=np.float64)
    roll[3, 0] = 1.0
    prepared = PreparedRollCosts(
        matrix=roll,
        event_id_matrix=np.full((12, 1), "", dtype=object),
        event_ids=(), dataset_identities=(), policy_id="supplied", timing="current_open",
        cost_basis="legacy_directional_gap",
    )
    for side in ("long", "short"):
        mats, _, _ = _mats()
        attached = attach_prepared_roll_costs(mats, prepared)
        portfolio = compile_portfolio(
            [_strat(side=side)], attached,
            options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
        )
        actual = run_simulation(
            portfolio, selector_mode="realtest",
            options={"liquidate_on_end": True},
        )
        expected = _run(side=side, roll=roll)
        np.testing.assert_allclose(actual.equity_curves, expected.equity_curves)


def test_direct_unknown_roll_cost_basis_fails_closed():
    mats, _, _ = _mats()
    mats["futures_roll_cost"] = np.zeros((12, 1), dtype=np.float64)
    mats["futures_roll_cost_basis"] = "absolute_notonal_v1"
    mats["roll_cost_policy"] = "apply"
    mats["roll_cost_source"] = "supplied_test_matrix"
    portfolio = compile_portfolio(
        [_strat(side="short")], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )
    with pytest.raises(ValueError, match="unsupported futures_roll_cost_basis"):
        run_simulation(
            portfolio, selector_mode="realtest",
            options={"liquidate_on_end": True},
        )


def test_present_roll_cost_requires_explicit_apply_policy() -> None:
    mats, d, n = _mats()
    mats["futures_roll_cost"] = np.zeros((d, n), dtype=np.float64)
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    with pytest.raises(ValueError, match="roll_cost_policy"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={"liquidate_on_end": True},
        )


def test_supplied_roll_cost_requires_source_provenance() -> None:
    mats, d, n = _mats()
    mats["futures_roll_cost"] = np.zeros((d, n), dtype=np.float64)
    mats["roll_cost_policy"] = "apply"
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    with pytest.raises(ValueError, match="roll_cost_source"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={"liquidate_on_end": True},
        )


def test_futures_run_without_roll_cost_data_requires_explicit_none_policy() -> None:
    mats, _, _ = _mats()
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    with pytest.raises(ValueError, match="roll_cost_policy"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={
                "liquidate_on_end": True,
                "continuous_futures_policy": "back_adjusted_continuous",
            },
        )


def test_explicit_none_policy_preserves_no_cost_futures_run() -> None:
    mats, _, _ = _mats()
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    actual = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={
            "liquidate_on_end": True,
            "continuous_futures_policy": "back_adjusted_continuous",
            "roll_cost_policy": "none",
        },
    )
    expected = _run(roll=None)

    np.testing.assert_array_equal(actual.equity_curves, expected.equity_curves)
    result = build_results(actual, portfolio)[-1]
    assert result["roll_cost_policy"] == "none"
    assert result["roll_cost_source"] == "explicit_none"


def test_explicit_none_policy_rejects_present_roll_cost_data() -> None:
    mats, d, n = _mats()
    mats["roll_cost_policy"] = "none"
    mats["futures_roll_cost"] = np.zeros((d, n), dtype=np.float64)
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    with pytest.raises(ValueError, match="conflicts with present roll-cost data"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={"liquidate_on_end": True},
        )


def test_explicit_none_policy_rejects_stale_roll_cost_source() -> None:
    mats, _, _ = _mats()
    mats["roll_cost_policy"] = "none"
    mats["roll_cost_source"] = "stale-cost-artifact"
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    with pytest.raises(ValueError, match="conflicts with present roll-cost data"):
        run_simulation(
            portfolio,
            selector_mode="realtest",
            options={"liquidate_on_end": True},
        )


def test_explicit_none_policy_allows_roll_event_annotations_without_cost_data() -> None:
    mats, d, n = _mats()
    mats["roll_cost_policy"] = "none"
    mats["futures_roll_event_id"] = np.full((d, n), "", dtype=object)
    mats["futures_roll_event_id"][3, 0] = "annotated-roll"
    portfolio = compile_portfolio(
        [_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7,
    )

    state = run_simulation(
        portfolio,
        selector_mode="realtest",
        options={"liquidate_on_end": True},
    )
    result = build_results(state, portfolio)[-1]

    assert result["roll_cost_policy"] == "none"
    assert result["roll_cost_source"] == "explicit_none"


def _trade(st):
    t = st.trades[0]
    return t[0] if t else None


def test_off_byte_identical():
    # no roll key vs an all-zero roll matrix => has_roll_cost False in both => bit-for-bit identical.
    none_run = _run(roll=None)
    zero_run = _run(roll=np.zeros((12, 1)))
    np.testing.assert_array_equal(none_run.equity_curves, zero_run.equity_curves)
    a, b = _trade(none_run), _trade(zero_run)
    assert a["entry_price"] == b["entry_price"] and a["pnl"] == b["pnl"]


def test_roll_cost_simple_long_debits_cash():
    # long 100sh; roll at bar 5 with front-back = 0.4 => cost = 0.4*100 = $40 to the long.
    roll = np.zeros((12, 1)); roll[5, 0] = 0.4
    base = _run(roll=None)
    rolled = _run(roll=roll)
    # roll is the only cash difference; final equity is exactly $40 lower
    assert abs((rolled.equity_curves[-1, 0] - base.equity_curves[-1, 0]) + 40.0) < 1e-6
    # roll must NOT re-base the entry (fill_price_exec continuity): entry price unchanged vs no-roll
    assert _trade(rolled)["entry_price"] == _trade(base)["entry_price"]


def test_roll_short_receives_cash():
    roll = np.zeros((12, 1)); roll[5, 0] = 0.4
    base = _run(side="short", roll=None)
    rolled = _run(side="short", roll=roll)
    # short receives the spread => final equity $40 HIGHER
    assert abs((rolled.equity_curves[-1, 0] - base.equity_curves[-1, 0]) - 40.0) < 1e-6
    rolled_attr = _run(side="short", roll=roll, attribute=True)
    assert float(_trade(rolled_attr)["roll_cost"]) > 0.0      # positive = credit to short


def test_roll_attribute_fields_present_and_signed():
    roll = np.zeros((12, 1)); roll[5, 0] = 0.4
    on = _trade(_run(roll=roll, attribute=True))
    assert "roll_cost" in on and "pnl_incl_roll" in on
    assert abs(float(on["roll_cost"]) - (-40.0)) < 1e-6       # signed: cost to long is negative
    assert abs(float(on["pnl_incl_roll"]) - (float(on["pnl"]) - 40.0)) < 1e-6
    off = _trade(_run(roll=roll, attribute=False))
    assert "roll_cost" not in off and "pnl_incl_roll" not in off


def test_roll_multi_roll_single_position_sums():
    # two rolls on one held position => roll_cost is their sum.
    roll = np.zeros((12, 1)); roll[3, 0] = 0.4; roll[7, 0] = 0.6
    t = _trade(_run(roll=roll, attribute=True))
    assert abs(float(t["roll_cost"]) - (-(0.4 + 0.6) * 100.0)) < 1e-6


def test_roll_nan_cell_skipped():
    roll = np.zeros((12, 1)); roll[5, 0] = np.nan
    st = _run(roll=roll)
    assert np.all(np.isfinite(st.equity_curves))             # NaN never reaches cash
    base = _run(roll=None)
    np.testing.assert_array_equal(st.equity_curves, base.equity_curves)  # NaN == no roll


def test_roll_multiple_symbols_independent():
    # 3 symbols; only sym1 rolls. sym0/sym2 untouched.
    d, n = 12, 3
    roll = np.zeros((d, n)); roll[5, 1] = 0.4
    mats, d, n = _mats(d=d, n=n)
    mats["futures_roll_cost"] = roll
    mats["roll_cost_policy"] = "apply"
    mats["roll_cost_source"] = "supplied_test_matrix"
    strat = _strat()
    p = compile_portfolio([strat], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    st = run_simulation(p, selector_mode="realtest",
                        options={"liquidate_on_end": True, "attribute_roll_per_trade": True})
    by_sym = {int(tr["symbol_idx"]): tr for tr in st.trades[0]}
    assert abs(float(by_sym[1]["roll_cost"]) - (-40.0)) < 1e-6
    assert float(by_sym[0].get("roll_cost", 0.0)) == 0.0
    assert float(by_sym[2].get("roll_cost", 0.0)) == 0.0


def test_present_invalid_roll_cost_matrix_fails_closed():
    mats, d, n = _mats()
    for bad in (np.zeros((d + 3, n)), np.array([[1.0, 2.0], [3.0]], dtype=object)):
        m = dict(mats)
        m["futures_roll_cost"] = bad
        m["roll_cost_policy"] = "apply"
        strat = _strat()
        p = compile_portfolio([strat], m, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
        with pytest.raises(ValueError, match="futures_roll_cost matrix"):
            run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True})


def test_roll_tracker_is_analytic_only():
    # A tracker observes roll economics and opt-in attribution without mutating the account.
    roll = np.zeros((12, 1)); roll[5, 0] = 0.4
    base = _run(roll=None, tracker=True)
    rolled = _run(roll=roll, attribute=True, tracker=True)
    np.testing.assert_array_equal(rolled.equity_curves[:, 0], base.equity_curves[:, 0])
    assert rolled.equity_curves[-1, 1] - base.equity_curves[-1, 1] == pytest.approx(-40.0)
    tr = _trade(rolled)
    assert tr is not None
    assert tr["roll_cost"] == pytest.approx(-40.)
    assert tr["pnl_incl_roll"] == pytest.approx(tr["pnl"] - 40.)


def _run_ledger(mats, *, attribute=False):
    p = compile_portfolio([_strat()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    return run_simulation(p, selector_mode="realtest", options={
        "liquidate_on_end": True, "attribute_roll_per_trade": attribute,
        "account_ledger_audit": True})


def test_an_overflowing_roll_sum_leaves_no_events_or_accruals():
    # ROLL-4: each position's roll is finite, the strategy's sum is not; the bar charges
    # nothing and leaves neither ledger events nor trade accruals behind
    mats, d, n = _mats(n=2)
    roll = np.zeros((d, n))
    roll[3, :] = 1e306  # x 100 contracts = 1e308 per position, 2e308 together
    roll[5, :] = 0.4
    mats.update(futures_roll_cost=roll, roll_cost_policy="apply", roll_cost_source="supplied_test_matrix")
    st = _run_ledger(mats, attribute=True)
    events = [e for e in st.account_ledger_events if e.component == "roll_cost"]
    assert [e.cash_delta for e in events] == [-40.0, -40.0]  # bar 5 only
    assert [t["roll_cost"] for t in st.trades[0]] == [-40.0, -40.0]
    assert np.all(np.isfinite(st.equity_curves[:, 0]))


def test_missing_roll_event_ids_are_no_source():
    # ROLL-5: None and NaN event ids are no source, not the text "None" / "nan"
    mats, d, n = _mats(n=3)
    roll = np.zeros((d, n))
    roll[4, :] = 0.4
    ids = np.full((d, n), "", dtype=object)
    ids[4, 0] = None
    ids[4, 1] = float("nan")
    ids[4, 2] = " roll-7 "
    mats.update(futures_roll_cost=roll, roll_cost_policy="apply", roll_cost_source="supplied_test_matrix",
                futures_roll_event_id=ids)
    st = _run_ledger(mats)
    tids = [e.transition_id for e in st.account_ledger_events if e.component == "roll_cost"]
    assert len(tids) == 3
    assert [t.split(":source:")[1] if ":source:" in t else None for t in tids] == [None, None, "roll-7"]


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("tracker", [False, True])
@pytest.mark.parametrize("cost", [None, 0., 0.4])
def test_roll_optional_ids_preserve_full_results_and_ledger(side, tracker, cost):
    from photontest.engine.state_digest import state_digest

    digests = []
    for bar_core in ("off", "auto"):
        for ids_kind in ("absent", "empty", "missing", "supplied"):
            mats, d, n = _mats(n=2)
            mats["roll_cost_policy"] = "none"
            if cost is not None:
                roll = np.zeros((d, n))
                roll[4] = cost
                mats.update(futures_roll_cost=roll, roll_cost_policy="apply",
                            roll_cost_source="supplied_test_matrix")
            if ids_kind != "absent":
                ids = np.full((d, n), "", dtype=object)
                if ids_kind == "missing":
                    ids[4] = [None, np.nan]
                elif ids_kind == "supplied":
                    ids[4] = [" roll-7 ", "roll-8"]
                mats["futures_roll_event_id"] = ids
            portfolio = compile_portfolio([_strat(side=side, tracker=tracker)], mats,
                options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
            state = run_simulation(portfolio, selector_mode="realtest", options={
                "bar_core": bar_core, "liquidate_on_end": True,
                "attribute_roll_per_trade": True, "account_ledger_audit": True})
            assert state.core_path == ("core" if bar_core == "auto" else None)
            events = [e for e in state.account_ledger_events if e.component == "roll_cost"]
            if cost and not tracker and ids_kind == "supplied":
                assert [e.transition_id.split(":source:")[-1] for e in events] == ["roll-7", "roll-8"]
            result = state_digest(build_results(state, portfolio), state.account_ledger_events,
                                  state.account_ledger_evidence_hash)
            digests.append((bar_core, ids_kind, result))
    # Absent, empty-string and missing IDs have the same events and transition IDs.
    assert len({digest for _, ids, digest in digests if ids != "supplied"}) == 1
    assert digests[3][2] == digests[7][2]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("cost", [None, 0.])
def test_roll_id_shape_validation_survives_absent_or_zero_cost(bar_core, cost):
    mats, d, n = _mats()
    mats["roll_cost_policy"] = "none"
    if cost is not None:
        mats.update(futures_roll_cost=np.zeros((d, n)), roll_cost_policy="apply",
                    roll_cost_source="supplied_test_matrix")
    mats["futures_roll_event_id"] = np.full((d - 1, n), "", dtype=object)
    portfolio = compile_portfolio([_strat()], mats,
        options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    with pytest.raises(ValueError, match="futures_roll_event_id matrix shape"):
        run_simulation(portfolio, options={"bar_core": bar_core})
