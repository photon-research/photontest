from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from photontest.futures_identity import (
    ContractObservation,
    PreparedRollCosts,
    RollCostPolicy,
    TransitionEvidencePacket,
    attach_prepared_roll_costs,
    build_roll_events,
    prepare_roll_cost_matrix,
    validate_attached_roll_cost_provenance,
)


START = datetime(2026, 3, 19, 21, tzinfo=timezone.utc)


def _event(
    *, to_multiplier="50", from_currency="USD", to_currency="USD",
    effective_days=1,
):
    observations = (
        ContractObservation(
            "ES", "ESH6", START, START + timedelta(days=120), "fixture", "v1", "r1",
            multiplier="50", currency=from_currency,
        ),
        ContractObservation(
            "ES", "ESM6", START + timedelta(days=effective_days), START + timedelta(days=120),
            "fixture", "v1", "r1", multiplier=to_multiplier, currency=to_currency,
        ),
    )
    return build_roll_events(
        observations,
        max_observation_gap=timedelta(days=effective_days + 1),
        complete_transition_evidence=frozenset(
            {("ES", "ESH6", "ESM6", START + timedelta(days=effective_days))}
        ),
        complete_transition_evidence_source="unit_test",
        complete_transition_evidence_revision="v1",
    )[0]


def test_notional_bps_preparation_charges_each_event_once() -> None:
    event = _event()
    prepared = prepare_roll_cost_matrix(
        events=(event,),
        dates=(START, START + timedelta(days=1)),
        symbols=("ES",),
        reference_prices=np.asarray([[5000.0], [5100.0]]),
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=2.0),
        engine_point_value=50.0,
    )
    assert prepared.matrix[:, 0].tolist() == pytest.approx([0.0, 1.02])
    assert prepared.event_ids == (event.event_id,)


def test_prepared_provenance_binds_financial_policy_and_artifact_inputs() -> None:
    kwargs = dict(
        events=(_event(),),
        dates=(START, START + timedelta(days=1)),
        symbols=("ES",),
        reference_prices=np.asarray([[5000.0], [5100.0]]),
        reference_price_basis="next_contract_current_open",
    )
    one_bps = prepare_roll_cost_matrix(
        **kwargs,
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        engine_point_value=50.0,
    )
    hundred_bps = prepare_roll_cost_matrix(
        **kwargs,
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=100.0),
        engine_point_value=50.0,
    )
    different_point_value = prepare_roll_cost_matrix(
        **kwargs,
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        engine_point_value=25.0,
    )
    different_reference_basis = prepare_roll_cost_matrix(
        **{**kwargs, "reference_price_basis": "next_contract_prior_close"},
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        engine_point_value=50.0,
    )
    different_reference_prices = prepare_roll_cost_matrix(
        **{**kwargs, "reference_prices": np.asarray([[5000.0], [5200.0]])},
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        engine_point_value=50.0,
    )
    one = attach_prepared_roll_costs({}, one_bps)["futures_roll_provenance"]
    hundred = attach_prepared_roll_costs({}, hundred_bps)["futures_roll_provenance"]
    point = attach_prepared_roll_costs({}, different_point_value)["futures_roll_provenance"]
    basis = attach_prepared_roll_costs({}, different_reference_basis)[
        "futures_roll_provenance"
    ]
    prices = attach_prepared_roll_costs({}, different_reference_prices)[
        "futures_roll_provenance"
    ]
    assert one["schema_version"] == "photontest.futures-roll-provenance.v3"
    assert one["cost_bps"] == 1.0
    assert hundred["cost_bps"] == 100.0
    assert one["engine_point_value"] == 50.0
    assert point["engine_point_value"] == 25.0
    assert one["reference_price_basis"] == "next_contract_current_open"
    assert basis["reference_price_basis"] == "next_contract_prior_close"
    assert one["reference_prices_identity"] != prices["reference_prices_identity"]
    assert len(one["reference_prices_identity"]) == 64
    assert len(one["matrix_identity"]) == 64
    assert one["matrix_identity"] != hundred["matrix_identity"]
    assert one["event_evidence"] == [
        {
            "event_id": _event().event_id,
            "evidence_status": "observed_complete",
            "evidence_identity": _event().evidence_identity,
        }
    ]
    packet = one["evidence_packets"][0]
    reconstructed = TransitionEvidencePacket(
        source=packet["source"],
        revision=packet["revision"],
        transitions=tuple(
            (
                root,
                prior,
                current,
                datetime.fromisoformat(effective),
            )
            for root, prior, current, effective in packet["transitions"]
        ),
    )
    assert reconstructed.identity == packet["evidence_identity"]


def test_multiplier_change_uses_next_contract_cash_basis() -> None:
    prepared = prepare_roll_cost_matrix(
        events=(_event(to_multiplier="25"),),
        dates=(START, START + timedelta(days=1)), symbols=("ES",),
        reference_prices=np.asarray([[5000.0], [5100.0]]),
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=2.0),
        engine_point_value=50.0,
    )
    assert prepared.matrix[1, 0] == pytest.approx(0.51)


def test_off_flat_and_conflict_negative_controls() -> None:
    shape = np.zeros((2, 1))
    off = prepare_roll_cost_matrix(
        events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
        reference_prices=np.ones((2, 1)), policy=RollCostPolicy(),
    )
    np.testing.assert_array_equal(off.matrix, shape)
    with pytest.raises(ValueError, match="conflict"):
        prepare_roll_cost_matrix(
            events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
            reference_prices=np.ones((2, 1)),
            supplied_matrix=np.asarray([[0.0], [0.1]]),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )


def test_supplied_precedence_does_not_claim_detected_event_identity() -> None:
    supplied = np.asarray([[0.0], [0.25]])
    prepared = prepare_roll_cost_matrix(
        events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
        reference_prices=np.ones((2, 1)), supplied_matrix=supplied,
        policy=RollCostPolicy(
            mode="synthetic_notional_bps", cost_bps=1.0,
            supplied_matrix_policy="supplied_precedence",
        ),
    )
    np.testing.assert_array_equal(prepared.matrix, supplied)
    assert prepared.event_ids == ()
    assert prepared.dataset_identities == ()
    provenance = attach_prepared_roll_costs({}, prepared)["futures_roll_provenance"]
    assert provenance["cost_source"] == "supplied"
    assert provenance["event_evidence"] == []
    assert provenance["reference_prices_identity"] is None


def test_duplicate_event_replay_fails_before_it_can_double_charge() -> None:
    event = _event()
    with pytest.raises(ValueError, match="duplicate roll event_id"):
        prepare_roll_cost_matrix(
            events=(event, event),
            dates=(START, START + timedelta(days=1)),
            symbols=("ES",),
            reference_prices=np.asarray([[5000.0], [5100.0]]),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
            engine_point_value=50.0,
        )


def test_explicit_zero_supplied_matrix_has_precedence_and_nan_fails_closed() -> None:
    zero = np.zeros((2, 1))
    prepared = prepare_roll_cost_matrix(
        events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
        reference_prices=np.ones((2, 1)), supplied_matrix=zero,
        policy=RollCostPolicy(
            mode="synthetic_notional_bps", cost_bps=1.0,
            supplied_matrix_policy="supplied_precedence",
        ),
    )
    np.testing.assert_array_equal(prepared.matrix, zero)
    with pytest.raises(ValueError, match="conflict"):
        prepare_roll_cost_matrix(
            events=(_event(),), dates=(START, START + timedelta(days=1)),
            symbols=("ES",), reference_prices=np.ones((2, 1)),
            supplied_matrix=zero,
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )
    with pytest.raises(ValueError, match="finite"):
        prepare_roll_cost_matrix(
            events=(_event(),), dates=(START, START + timedelta(days=1)),
            symbols=("ES",), reference_prices=np.ones((2, 1)),
            supplied_matrix=np.asarray([[0.0], [np.nan]]),
            policy=RollCostPolicy(
                mode="synthetic_notional_bps", cost_bps=1.0,
                supplied_matrix_policy="supplied_precedence",
            ),
        )


def test_preparation_rejects_ambiguous_domain_keys() -> None:
    kwargs = dict(
        events=(_event(),), reference_prices=np.ones((2, 1)),
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
    )
    with pytest.raises(ValueError, match="dates must be unique"):
        prepare_roll_cost_matrix(
            dates=(START, START), symbols=("ES",), **kwargs,
        )
    with pytest.raises(ValueError, match="symbols must be unique"):
        prepare_roll_cost_matrix(
            dates=(START, START + timedelta(days=1)), symbols=("ES", " es "),
            reference_prices=np.ones((2, 2)), events=(_event(),),
            policy=kwargs["policy"],
        )


def test_actual_execution_and_synthetic_costs_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        prepare_roll_cost_matrix(
            events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
            reference_prices=np.ones((2, 1)),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
            actual_contract_execution_costs=True,
        )


def test_sparse_or_unvalidated_transition_cannot_generate_cost() -> None:
    observations = (
        ContractObservation(
            "ES", "ESH6", START, START + timedelta(days=120),
            "fixture", "v1", "r1", multiplier="50", currency="USD",
        ),
        ContractObservation(
            "ES", "ESU6", START + timedelta(days=60), START + timedelta(days=120),
            "fixture", "v1", "r1", multiplier="50", currency="USD",
        ),
    )
    sparse = build_roll_events(
        observations, max_observation_gap=timedelta(days=2)
    )[0]
    with pytest.raises(ValueError, match="observed_complete"):
        prepare_roll_cost_matrix(
            events=(sparse,), dates=(START, START + timedelta(days=60)),
            symbols=("ES",), reference_prices=np.ones((2, 1)),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )


def test_adjacent_contract_skip_is_not_complete_without_explicit_evidence() -> None:
    adjacent = (
        ContractObservation(
            "ES", "ESH6", START, START + timedelta(days=2),
            "fixture", "v1", "r1", multiplier="50", currency="USD",
        ),
        ContractObservation(
            "ES", "ESU6", START + timedelta(days=1), START + timedelta(days=2),
            "fixture", "v1", "r1", multiplier="50", currency="USD",
        ),
    )
    event = build_roll_events(
        adjacent, max_observation_gap=timedelta(days=2)
    )[0]
    assert event.evidence_status == "interval_unvalidated"
    with pytest.raises(ValueError, match="observed_complete"):
        prepare_roll_cost_matrix(
            events=(event,), dates=(START, START + timedelta(days=1)),
            symbols=("ES",), reference_prices=np.ones((2, 1)),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )


@pytest.mark.parametrize("bad_price", [np.nan, 0.0, -1.0])
def test_unavailable_next_contract_price_fails_closed(bad_price: float) -> None:
    prices = np.asarray([[5000.0], [bad_price]])
    with pytest.raises(ValueError, match="reference price"):
        prepare_roll_cost_matrix(
            events=(_event(),), dates=(START, START + timedelta(days=1)), symbols=("ES",),
            reference_prices=prices,
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )


def test_cross_currency_roll_requires_fx_policy() -> None:
    with pytest.raises(ValueError, match="FX policy"):
        prepare_roll_cost_matrix(
            events=(_event(to_currency="EUR"),),
            dates=(START, START + timedelta(days=1)), symbols=("ES",),
            reference_prices=np.ones((2, 1)),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        )


def test_prepared_costs_attach_copy_on_write_and_refuse_double_source() -> None:
    prepared = prepare_roll_cost_matrix(
        events=(_event(),), dates=(START, START + timedelta(days=1)),
        symbols=("ES",), reference_prices=np.ones((2, 1)),
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
    )
    original = {"C": np.ones((2, 1))}
    attached = attach_prepared_roll_costs(original, prepared)
    assert "futures_roll_cost" not in original
    assert attached["futures_roll_event_id"][1, 0] == _event().event_id
    assert attached["futures_roll_cost_basis"] == "absolute_notional_v1"
    assert attached["roll_cost_policy"] == "apply"
    assert attached["futures_roll_provenance"]["roll_cost_policy"] == "apply"
    with pytest.raises(ValueError, match="conflict"):
        attach_prepared_roll_costs({"futures_roll_cost": np.zeros((2, 1))}, prepared)
    with pytest.raises(ValueError, match="conflict"):
        attach_prepared_roll_costs({"roll_cost_policy": "none"}, prepared)


def test_prepared_cost_artifact_is_immutable_and_attachment_rejects_identity_drift() -> None:
    def prepared_costs():
        return prepare_roll_cost_matrix(
            events=(_event(),),
            dates=(START, START + timedelta(days=1)),
            symbols=("ES",),
            reference_prices=np.asarray([[5000.0], [5100.0]]),
            policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
            engine_point_value=50.0,
        )

    immutable = prepared_costs()
    assert immutable.matrix.flags.writeable is False
    assert immutable.event_id_matrix.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        immutable.matrix[1, 0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        immutable.event_id_matrix[1, 0] = "tampered"

    tampered_cost = prepared_costs()
    tampered_cost.matrix.setflags(write=True)
    tampered_cost.matrix[1, 0] = 999.0
    with pytest.raises(ValueError, match="matrix identity drift"):
        attach_prepared_roll_costs({}, tampered_cost)

    tampered_event = prepared_costs()
    tampered_event.event_id_matrix.setflags(write=True)
    tampered_event.event_id_matrix[1, 0] = "tampered"
    with pytest.raises(ValueError, match="event-id matrix identity drift"):
        attach_prepared_roll_costs({}, tampered_event)

    attached = attach_prepared_roll_costs({}, prepared_costs())
    assert attached["futures_roll_cost"].flags.writeable is False
    assert attached["futures_roll_event_id"].flags.writeable is False
    attached["futures_roll_cost"].setflags(write=True)
    attached["futures_roll_cost"][1, 0] = 999.0
    with pytest.raises(ValueError, match="cost matrix identity drift"):
        validate_attached_roll_cost_provenance(attached)


def test_prepared_cost_discriminated_authority_invariants_fail_closed() -> None:
    detected = prepare_roll_cost_matrix(
        events=(_event(),),
        dates=(START, START + timedelta(days=1)),
        symbols=("ES",),
        reference_prices=np.asarray([[5000.0], [5100.0]]),
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=1.0),
        engine_point_value=50.0,
    )
    invalid_detected = (
        ({"policy_id": ""}, "policy_id"),
        ({"timing": "tomorrow"}, "timing"),
        ({"policy_mode": "off"}, "synthetic_notional_bps"),
        ({"cost_basis": "legacy_directional_gap"}, "absolute_notional_v1"),
        ({"event_ids": ("not-a-hash",)}, "SHA-256"),
        ({"event_evidence": ()}, "cover each event"),
        ({"evidence_packets": ()}, "packets must match"),
        ({"reference_price_basis": None}, "reference-price provenance"),
        (
            {
                "event_id_matrix": np.full(detected.matrix.shape, "", dtype=object),
                "event_id_matrix_identity": None,
            },
            "contain each event exactly once",
        ),
    )
    for changes, message in invalid_detected:
        with pytest.raises(ValueError, match=message):
            replace(detected, **changes)

    supplied = PreparedRollCosts(
        matrix=np.asarray([[0.0], [1.0]]),
        event_id_matrix=np.full((2, 1), "", dtype=object),
        event_ids=(),
        dataset_identities=(),
        policy_id="supplied",
        timing="current_open",
        cost_basis="legacy_directional_gap",
    )
    with pytest.raises(ValueError, match="legacy directional basis"):
        replace(supplied, cost_basis="absolute_notional_v1")
    no_source = replace(
        supplied, cost_source="none", matrix=np.zeros((2, 1)), matrix_identity=None
    )
    with pytest.raises(ValueError, match="must be zero"):
        replace(no_source, matrix=np.ones((2, 1)), matrix_identity=None)


def test_prepared_cost_basis_rejects_unknown_money_path_semantics() -> None:
    with pytest.raises(ValueError, match="unsupported prepared roll cost_basis"):
        # Runtime validation is required even when a caller bypasses static typing.
        from photontest.futures_identity import PreparedRollCosts

        PreparedRollCosts(
            matrix=np.zeros((1, 1)), event_id_matrix=np.full((1, 1), "", dtype=object),
            event_ids=(), dataset_identities=(), policy_id="x", timing="current_open",
            cost_basis="absolute_notonal_v1",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("policy", "expected_basis"),
    [
        (RollCostPolicy(), "legacy_directional_gap"),
        (
            RollCostPolicy(
                mode="synthetic_notional_bps", cost_bps=1.0,
                supplied_matrix_policy="supplied_precedence",
            ),
            "legacy_directional_gap",
        ),
    ],
)
def test_supplied_matrix_attach_preserves_legacy_directional_basis(
    policy: RollCostPolicy,
    expected_basis: str,
) -> None:
    supplied = np.asarray([[0.0], [1.0], [0.0]])
    prepared = prepare_roll_cost_matrix(
        events=(_event(),),
        dates=(START, START + timedelta(days=1), START + timedelta(days=2)),
        symbols=("ES",), reference_prices=np.ones((3, 1)),
        supplied_matrix=supplied, policy=policy,
    )
    attached = attach_prepared_roll_costs(
        {"C": np.ones((3, 1))}, prepared
    )
    assert prepared.cost_basis == expected_basis
    assert attached["futures_roll_cost_basis"] == expected_basis
    assert attached["futures_roll_provenance"]["cost_basis"] == expected_basis


@pytest.mark.parametrize("position_side", ["long", "short"])
@pytest.mark.parametrize("quantity", [2.0, 0.5])
def test_prepared_event_charges_held_notional_once_through_pc1_ledger(
    position_side: str, quantity: float,
) -> None:
    dates = (START, START + timedelta(days=1), START + timedelta(days=2))
    prices = np.asarray([[5000.0], [5100.0], [5200.0]])
    prepared = prepare_roll_cost_matrix(
        events=(_event(),), dates=dates, symbols=("ES",),
        reference_prices=prices,
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=2.0),
        engine_point_value=50.0,
    )
    entry = np.asarray([[True], [False], [False]])
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(),
        "C": prices.copy(), "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool), "entry": entry,
    }

    class _Strategy:
        name = "es"
        side = position_side
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    _Strategy.quantity = quantity

    def run(mats, *, roll_cost_bps=0.0, include_portfolio=False):
        portfolio = compile_portfolio(
            [_Strategy()], mats, options={"use_prev_bar_for_entries": False},
            initial_capital=1_000_000.0,
        )
        portfolio.bar_dates = list(dates)
        state = run_simulation(
            portfolio, selector_mode="realtest",
            options={
                "point_value": 50.0, "liquidate_on_end": True,
                "account_ledger_audit": True, "roll_cost_bps": roll_cost_bps,
            },
        )
        return (state, portfolio) if include_portfolio else state

    tampered_cost = attach_prepared_roll_costs(matrices, prepared)
    tampered_cost["futures_roll_cost"].setflags(write=True)
    tampered_cost["futures_roll_cost"][1, 0] = 999.0
    with pytest.raises(ValueError, match="cost matrix identity drift"):
        run(tampered_cost)
    tampered_event = attach_prepared_roll_costs(matrices, prepared)
    tampered_event["futures_roll_event_id"].setflags(write=True)
    tampered_event["futures_roll_event_id"][1, 0] = "tampered"
    with pytest.raises(ValueError, match="event-id matrix identity drift"):
        run(tampered_event)
    tampered_provenance = attach_prepared_roll_costs(matrices, prepared)
    tampered_provenance["futures_roll_provenance"]["cost_bps"] = 999.0
    with pytest.raises(ValueError, match="provenance identity drift"):
        run(tampered_provenance)

    base = run(matrices)
    charged = run(attach_prepared_roll_costs(matrices, prepared))
    replayed = run(attach_prepared_roll_costs(matrices, prepared))
    charged_with_legacy_option = run(
        attach_prepared_roll_costs(matrices, prepared), roll_cost_bps=2.0
    )
    expected_cost = 51.0 * quantity
    assert charged.equity_curves[-1, 0] - base.equity_curves[-1, 0] == pytest.approx(
        -expected_cost
    )
    assert charged_with_legacy_option.equity_curves[-1, 0] == pytest.approx(
        charged.equity_curves[-1, 0]
    )
    np.testing.assert_array_equal(replayed.equity_curves, charged.equity_curves)
    roll_events = [
        event for event in charged.account_ledger_events or ()
        if event.component == "roll_cost"
    ]
    assert len(roll_events) == 1
    assert _event().event_id in roll_events[0].transition_id
    state, portfolio = run(
        attach_prepared_roll_costs(matrices, prepared), include_portfolio=True
    )
    results = build_results(state, portfolio)
    provenance = results[-1]["futures_roll_provenance"]
    assert provenance["schema_version"] == "photontest.futures-roll-provenance.v3"
    assert provenance["event_ids"] == [_event().event_id]
    assert provenance["dataset_identities"] == list(prepared.dataset_identities)
    assert provenance["policy_id"] == "observed_roll_notional_bps_v1"
    assert provenance["cost_bps"] == 2.0
    assert provenance["engine_point_value"] == 50.0
    assert provenance["matrix_identity"] == prepared.matrix_identity
    assert provenance["event_evidence"][0]["evidence_identity"] == _event().evidence_identity
    assert provenance["timing"] == "current_open"


def test_roll_cost_does_not_charge_a_position_flat_before_roll() -> None:
    dates = tuple(START + timedelta(days=offset) for offset in range(4))
    prices = np.asarray([[5000.0], [5050.0], [5100.0], [5150.0]])
    prepared = prepare_roll_cost_matrix(
        events=(_event(effective_days=2),),
        dates=dates,
        symbols=("ES",),
        reference_prices=prices,
        policy=RollCostPolicy(mode="synthetic_notional_bps", cost_bps=2.0),
        engine_point_value=50.0,
    )
    matrices = {
        "O": prices.copy(), "H": prices.copy(), "L": prices.copy(),
        "C": prices.copy(), "V": np.full_like(prices, 1_000_000.0),
        "is_in_universe": np.ones_like(prices, dtype=bool),
        "entry": np.asarray([[True], [False], [False], [False]]),
    }

    class _FlatBeforeRoll:
        name = "es_flat"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 2.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "1"

    def run(mats):
        portfolio = compile_portfolio(
            [_FlatBeforeRoll()], mats,
            options={"use_prev_bar_for_entries": False},
            initial_capital=1_000_000.0,
        )
        portfolio.bar_dates = list(dates)
        return run_simulation(
            portfolio,
            selector_mode="realtest",
            options={
                "point_value": 50.0,
                "liquidate_on_end": True,
                "account_ledger_audit": True,
            },
        )

    base = run(matrices)
    charged = run(attach_prepared_roll_costs(matrices, prepared))
    assert base.trades[0], "negative control must enter and exit before the roll"
    np.testing.assert_array_equal(charged.equity_curves, base.equity_curves)
    assert not [
        event for event in charged.account_ledger_events or ()
        if event.component == "roll_cost"
    ]

    never_entered = dict(matrices)
    never_entered["entry"] = np.zeros_like(matrices["entry"], dtype=bool)
    never_base = run(never_entered)
    never_charged = run(attach_prepared_roll_costs(never_entered, prepared))
    assert not never_base.trades[0]
    np.testing.assert_array_equal(
        never_charged.equity_curves, never_base.equity_curves
    )
    assert not [
        event for event in never_charged.account_ledger_events or ()
        if event.component == "roll_cost"
    ]
