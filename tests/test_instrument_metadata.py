from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from photontest.instrument_metadata import (
    InstrumentMetadata,
    OrderNormalizationPolicy,
    normalize_order,
    round_to_increment,
    hydrate_instrument_metadata_map,
)


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def metadata(**overrides):
    values = dict(
        symbol="BTCUSDT", venue="BINANCE", revision="r1", effective_at=NOW,
        source="broker_fact", price_increment="0.1", quantity_increment="0.001",
        minimum_quantity="0.001", minimum_notional="10", point_value="1",
        price_currency="USDT", quantity_currency="BTC",
    )
    values.update(overrides)
    return InstrumentMetadata(**values)


def test_metadata_is_canonical_and_distinguishes_unknown_from_explicit_fact():
    first = metadata(price_increment="0.10")
    same = metadata(price_increment=Decimal("0.1"))
    unknown = metadata(price_increment=None)
    assert first.identity_hash == same.identity_hash
    assert first.identity_hash != unknown.identity_hash
    assert first.canonical_dict()["price_increment"] == "0.1"


def test_canonical_metadata_hydrates_after_json_persistence_round_trip():
    import json

    original = metadata(fact_provenance=(("point_value", "broker_fact"),))
    persisted = json.loads(json.dumps({"BTCUSDT": original.canonical_dict()}))
    hydrated = hydrate_instrument_metadata_map(persisted)
    assert hydrated["BTCUSDT"] == original
    assert hydrated["BTCUSDT"].identity_hash == original.identity_hash


def test_fact_provenance_is_canonical_and_part_of_identity():
    broker = metadata(fact_provenance=(("price_increment", "broker_fact"),))
    assumed = metadata(fact_provenance=(("price_increment", "assumed_policy_default"),))
    assert broker.identity_hash != assumed.identity_hash
    assert broker.canonical_dict()["fact_provenance"] == {"price_increment": "broker_fact"}


@pytest.mark.parametrize("field,value", [("price_increment", 0), ("quantity_increment", -1), ("point_value", float("nan"))])
def test_metadata_rejects_invalid_facts(field, value):
    with pytest.raises(ValueError):
        metadata(**{field: value})


def test_metadata_revision_window_is_enforced():
    facts = metadata(expires_at=NOW + timedelta(days=1))
    facts.assert_current(NOW)
    with pytest.raises(ValueError, match="not_yet_effective"):
        facts.assert_current(NOW - timedelta(seconds=1))
    with pytest.raises(ValueError, match="metadata_stale"):
        facts.assert_current(NOW + timedelta(days=1))


@pytest.mark.parametrize("value,mode,expected", [
    ("10.05", "nearest_half_away", "10.1"),
    ("-10.05", "nearest_half_away", "-10.1"),
    ("10.01", "up", "10.1"),
    ("10.09", "down", "10.0"),
    ("-10.01", "up", "-10.0"),
    ("-10.09", "down", "-10.1"),
])
def test_decimal_lattice_rounding(value, mode, expected):
    assert round_to_increment(value, "0.1", mode) == Decimal(expected)


@pytest.mark.parametrize("mode", ["nearest_half_away", "up", "down"])
def test_decimal_lattice_rounding_scales_metamorphically(mode):
    base = round_to_increment("10.05", "0.1", mode)
    scaled = round_to_increment("100.5", "1", mode)

    assert scaled == base * 10


@pytest.mark.parametrize("side,order_type,field,value,expected", [
    ("buy", "limit", "limit_price", "100.04", "100.0"),
    ("sell", "limit", "limit_price", "100.04", "100.1"),
    ("buy", "stop", "stop_price", "100.04", "100.1"),
    ("sell", "stop", "stop_price", "100.04", "100.0"),
])
def test_conservative_price_policy(side, order_type, field, value, expected):
    kwargs = {field: value}
    result = normalize_order(
        metadata=metadata(), policy=OrderNormalizationPolicy(), side=side,
        order_type=order_type, quantity="0.2", metadata_at=NOW, **kwargs,
    )
    assert getattr(result, field).normalized == Decimal(expected)


@pytest.mark.parametrize(
    "side,value,expected",
    [
        ("buy", "100.04", "100.0"),
        ("sell", "100.04", "100.1"),
    ],
)
def test_loc_uses_limit_order_rounding_policy(side, value, expected):
    result = normalize_order(
        metadata=metadata(),
        policy=OrderNormalizationPolicy(),
        side=side,
        order_type="loc",
        quantity="0.2",
        limit_price=value,
        metadata_at=NOW,
    )

    assert result.limit_price.normalized == Decimal(expected)


def test_normalization_is_idempotent_and_evidence_is_stable():
    args = dict(metadata=metadata(), policy=OrderNormalizationPolicy(), side="buy", order_type="limit", metadata_at=NOW)
    first = normalize_order(quantity="0.2009", limit_price="100.04", **args)
    second = normalize_order(quantity=first.quantity.normalized, limit_price=first.limit_price.normalized, **args)
    assert first.quantity.action == first.limit_price.action == "rounded"
    assert second.quantity.action == second.limit_price.action == "unchanged"
    assert first.quantity.normalized == second.quantity.normalized
    assert first.limit_price.normalized == second.limit_price.normalized
    assert first.evidence_hash == first.evidence_hash


def test_minimums_use_normalized_values_and_explicit_reference_price():
    below_qty = normalize_order(metadata=metadata(), policy=OrderNormalizationPolicy(), side="buy", order_type="market", quantity="0.0009", reference_price="50000", metadata_at=NOW)
    assert below_qty.rejected
    assert "quantity_rounded_to_zero" in below_qty.reason_codes
    missing_ref = normalize_order(metadata=metadata(), policy=OrderNormalizationPolicy(), side="buy", order_type="market", quantity="1", metadata_at=NOW)
    assert missing_ref.rejected
    assert "minimum_notional_reference_price_missing" in missing_ref.reason_codes


def test_minimum_notional_includes_point_value_after_quantity_rounding():
    facts = metadata(
        quantity_increment="1",
        minimum_quantity="1",
        minimum_notional="1000",
        point_value="50",
    )
    below = normalize_order(
        metadata=facts,
        policy=OrderNormalizationPolicy(),
        side="buy",
        order_type="market",
        quantity="1.9",
        reference_price="19",
        metadata_at=NOW,
    )
    at_boundary = normalize_order(
        metadata=facts,
        policy=OrderNormalizationPolicy(),
        side="buy",
        order_type="market",
        quantity="1.9",
        reference_price="20",
        metadata_at=NOW,
    )

    assert below.quantity.normalized == Decimal("1")
    assert below.reason_codes == ("below_minimum_notional",)
    assert at_boundary.rejected is False


def test_stop_limit_relationship_is_rechecked_after_rounding():
    result = normalize_order(
        metadata=metadata(), policy=OrderNormalizationPolicy(), side="buy",
        order_type="stop_limit", quantity="1", stop_price="100.04",
        limit_price="100.04", metadata_at=NOW,
    )
    assert result.rejected
    assert result.reason_codes == ("stop_limit_relationship_invalid_after_rounding",)
