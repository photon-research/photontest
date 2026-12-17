"""The fixture helper must not be able to paper over the guard it exists to satisfy.

A live deployment must declare `account_model`, `asset_class` and non-empty
`instrument_metadata_by_symbol`. `live_account_options` supplies those for fixtures written before
that requirement — which makes it the obvious place for a test to go green while describing an
account that could not hold the instrument it trades.

A review found precisely that: a Bybit deployment declaring `defaultType: "swap"` was handed
`usdt_crypto_spot`. These tests pin the properties that stop the helper being a bypass.
"""

from __future__ import annotations

import pytest

from photontest.account_models import ACCOUNT_MODELS
from tests.live_account_fixtures import (
    crypto_perp_account_options,
    far_future_iso,
    live_account_options,
)


def test_every_mapped_model_actually_exists_in_the_engine() -> None:
    """A typo'd model id would fail deep in the service rather than here."""
    from tests.live_account_fixtures import _VENUE_ACCOUNTS

    for venue, (model_id, asset_class) in _VENUE_ACCOUNTS.items():
        assert model_id in ACCOUNT_MODELS, f"{venue} maps to unknown model {model_id!r}"
        model = ACCOUNT_MODELS[model_id]
        assert asset_class in model.asset_classes, (
            f"{venue} pairs model {model_id!r} with asset_class {asset_class!r}, which that "
            f"model does not support ({model.asset_classes})"
        )


def test_unknown_venue_raises_rather_than_defaulting_to_equities() -> None:
    """The silent-fallback defect.

    Falling back to NYSE would attach a US cash-equities contract to, say, a crypto perpetual
    deployment, and the test would pass describing an impossible account.
    """
    with pytest.raises(KeyError, match="no account model mapped"):
        live_account_options("BINANCE_FUTURES")


def test_unknown_venue_is_allowed_when_the_model_is_explicit() -> None:
    """Raising must not block a caller who knows what they want."""
    opts = live_account_options(
        "SOMETHING_NEW", account_model="usdt_crypto_spot", asset_class="crypto_spot"
    )
    assert opts["account_model"] == "usdt_crypto_spot"


def test_perp_helper_yields_a_margin_capable_model_not_spot() -> None:
    """The distinction is real, not a label: perp permits margin/shorting, spot does not."""
    spot = live_account_options("CRYPTO")
    perp = crypto_perp_account_options()
    assert spot["account_model"] == "usdt_crypto_spot"
    assert perp["account_model"] == "usdt_crypto_linear_perp"
    assert ACCOUNT_MODELS[perp["account_model"]].supports_shorting
    assert not ACCOUNT_MODELS[spot["account_model"]].supports_shorting
    assert ACCOUNT_MODELS[perp["account_model"]].supports_leverage
    assert not ACCOUNT_MODELS[spot["account_model"]].supports_leverage


def test_metadata_is_never_empty() -> None:
    """An empty dict is rejected by the same guard, so the helper must refuse to build one."""
    with pytest.raises(ValueError, match="at least one symbol"):
        live_account_options("NYSE", symbols=[])


def test_futures_point_value_matches_the_contract_not_one() -> None:
    """A futures fixture declaring multiplier 50 while metadata said 1.0 is a contradiction."""
    opts = live_account_options("CME")
    values = {m["point_value"] for m in opts["instrument_metadata_by_symbol"].values()}
    assert values == {50.0}
    equity = live_account_options("NYSE")
    assert {m["point_value"] for m in equity["instrument_metadata_by_symbol"].values()} == {1.0}


def test_currency_follows_the_asset_class() -> None:
    assert all(
        m["price_currency"] == "USDT"
        for m in live_account_options("CRYPTO")["instrument_metadata_by_symbol"].values()
    )
    assert all(
        m["price_currency"] == "USD"
        for m in live_account_options("NYSE")["instrument_metadata_by_symbol"].values()
    )


def test_caller_symbols_win_over_defaults() -> None:
    """A fixture whose risk_policy names symbols must be able to match them exactly."""
    opts = live_account_options("NYSE", symbols=("TSLA",))
    assert set(opts["instrument_metadata_by_symbol"]) == {"TSLA"}


def test_far_future_expiry_is_actually_in_the_future() -> None:
    """The whole point: it cannot rot the way a hardcoded 2026-07-21 did."""
    from datetime import datetime, timezone

    parsed = datetime.strptime(far_future_iso(), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert (parsed - datetime.now(timezone.utc)).days > 3000
