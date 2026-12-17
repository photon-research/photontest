"""Compliant `portfolio_options` for live-mode deployment fixtures.

Since 2026-07-23 (`d76c37d5`) a **live** deployment must declare an account contract:
`account_model`, `asset_class`, and a non-empty `instrument_metadata_by_symbol`. The guard sits
in `LiveTradingService._resolve_live_account_capabilities` and fires on
`is_live_mode or has_account_contract`, so paper deployments are unaffected.

That guard is correct — a live deployment genuinely should declare what kind of account it
trades and what the instruments are — but it landed after most live-mode test fixtures were
written, leaving 56 of them failing with:

    RuntimeError: Live deployment requires portfolio_options.account_model and asset_class

These helpers exist so the fix is one reviewed decision applied consistently, rather than
fifteen files each inventing their own dictionary. **They must not be used to paper over the
requirement**: pick the model that matches what the test actually trades, and pass the symbols
the test actually uses.

Note on `required_symbols`: the service uses `risk_policy["symbols"]` when present and falls back
to `instrument_metadata_by_symbol.keys()` otherwise. So a fixture whose risk policy names symbols
must list those same symbols here, or validation will fail for a real reason.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping

def far_future_iso(days: int = 3650) -> str:
    """An expiry far enough ahead that the test cannot rot.

    Five live fixtures hardcoded `"expires_at": "2026-07-21T10:00:00Z"`. On 2026-07-21 they
    began failing on their own, with no code change — tests that wanted a *valid* certification
    started getting `certification_expired`, and the failures looked like a regression in the
    certification code. One fixture in the same suite already used `2099-01-01`, which is the
    right instinct.

    Relative rather than a distant literal so the intent reads as "valid", not "valid until an
    arbitrary year". Tests that deliberately exercise the *expired* path should pass an explicit
    past date instead of calling this.
    """
    return (_FAR_FUTURE_BASE + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


# Frozen once per test process. far_future_iso() feeds registry fixtures whose getter is
# called BOTH when a deployment selection is saved (create) and when it is revalidated
# (enable), and revalidation compares the two dicts for exact equality. With a live clock
# the second could tick between those calls, making the two expires_at strings differ -
# an intermittent saved_certification_provenance_mismatch refusal (~1-in-5). Freezing the
# base keeps every call in one process identical while staying "relative to now" across
# runs, so the fixtures still cannot rot the way the 2026-07-21 hardcoded dates did.
_FAR_FUTURE_BASE = datetime.now(timezone.utc)

# Venue -> (account_model, asset_class), matching `photontest.account_models.ACCOUNT_MODELS`.
# Deliberately conservative: cash equities rather than margin, spot rather than perp, so a
# fixture cannot silently acquire leverage or shorting capability it never asked for.
_VENUE_ACCOUNTS: Mapping[str, tuple[str, str]] = {
    "NYSE": ("usd_cash_equities", "equity"),
    "NASDAQ": ("usd_cash_equities", "equity"),
    "ARCA": ("usd_cash_equities", "equity"),
    "CME": ("usd_futures_margin", "futures"),
    "CRYPTO": ("usdt_crypto_spot", "crypto_spot"),
}

_CURRENCY_BY_ASSET_CLASS: Mapping[str, str] = {
    "equity": "USD",
    "futures": "USD",
    "crypto_spot": "USDT",
    "crypto_linear_perp": "USDT",
}

# Contract multipliers should match what the fixture's own broker setup declares — the futures
# tests here declare `multiplier: 50`, so metadata claiming `point_value: 1.0` contradicted them.
# Corrected on those grounds alone: it did **not** fix the four futures failures, which remain
# open and are not an account-contract problem. Do not read this as a proven cause.
_DEFAULT_POINT_VALUE_BY_ASSET_CLASS: Mapping[str, float] = {
    "equity": 1.0,
    "futures": 50.0,  # ES; override explicitly for other contracts
    "crypto_spot": 1.0,
    "crypto_linear_perp": 1.0,
}

DEFAULT_SYMBOLS_BY_VENUE: Mapping[str, tuple[str, ...]] = {
    "NYSE": ("AAPL", "MSFT"),
    "NASDAQ": ("AAPL", "MSFT"),
    "ARCA": ("SPY",),
    # The ROOT symbol first: futures desired-orders carry `symbol="ES"` with the contract
    # month in `contract_spec.local_symbol`, and the capability gate validates the ORDER
    # symbol. Metadata listing only contract months (ESH5...) rejected every ES order as
    # "outside the validated symbol set" — silently, because the roll path treats a rejected
    # leg as nothing-to-do. That was the actual cause behind the "no order created at all"
    # futures failures; two earlier hypotheses (roll-target contract, point_value) were
    # refuted because they never addressed the symbol the gate checks.
    "CME": ("ES", "ESH5", "ESM6", "ESZ5"),
    "CRYPTO": ("BTC/USDT:USDT", "ETH/USDT:USDT"),
}


def live_account_options(
    venue: str = "NYSE",
    symbols: Iterable[str] | None = None,
    *,
    account_model: str | None = None,
    asset_class: str | None = None,
    point_value: float | None = None,
    **extra: object,
) -> dict:
    """Build `portfolio_options` satisfying the live account contract.

    `venue` selects a sensible model; override `account_model`/`asset_class` explicitly when a
    test is specifically about margin, futures or perpetuals. `symbols` must cover whatever the
    deployment's `risk_policy` names, because the service validates against those, and
    `point_value` must match the contract multiplier the fixture's own broker setup declares.
    """
    venue_key = str(venue or "NYSE").upper()
    if account_model is None or asset_class is None:
        if venue_key not in _VENUE_ACCOUNTS:
            # Deliberately not falling back to NYSE. A silent default would attach a US cash
            # equities contract to, say, a crypto perpetual deployment, and the test would pass
            # with a semantically false account model — the exact way this helper could paper
            # over the guard it exists to satisfy.
            raise KeyError(
                f"no account model mapped for venue {venue_key!r}; add it to _VENUE_ACCOUNTS "
                "or pass account_model= and asset_class= explicitly"
            )
        resolved_model, resolved_class = _VENUE_ACCOUNTS[venue_key]
        account_model = account_model or resolved_model
        asset_class = asset_class or resolved_class

    chosen = tuple(symbols) if symbols is not None else DEFAULT_SYMBOLS_BY_VENUE.get(
        venue_key, DEFAULT_SYMBOLS_BY_VENUE["NYSE"]
    )
    if not chosen:
        raise ValueError(
            "live_account_options needs at least one symbol: an empty "
            "instrument_metadata_by_symbol is rejected by the same guard"
        )

    currency = _CURRENCY_BY_ASSET_CLASS.get(str(asset_class), "USD")
    if point_value is None:
        point_value = _DEFAULT_POINT_VALUE_BY_ASSET_CLASS.get(str(asset_class), 1.0)
    options: dict = {
        "account_model": account_model,
        "asset_class": asset_class,
        "instrument_metadata_by_symbol": {
            str(symbol): {"price_currency": currency, "point_value": point_value}
            for symbol in chosen
        },
    }
    options.update(extra)
    return options


def crypto_perp_account_options(symbols: Iterable[str] | None = None, **extra: object) -> dict:
    """A **perpetual** crypto contract, for a deployment whose broker declares `defaultType: swap`.

    Exists because `live_account_options("CRYPTO")` resolves to `usdt_crypto_spot`, and attaching
    a spot account model to a perpetual deployment is a semantically false fixture: the test would
    go green while describing an account that cannot hold the instrument it trades. A review caught
    exactly that on one live Bybit-swap deployment.

    `usdt_crypto_linear_perp` differs from spot in ways a test can depend on — it permits margin,
    shorting and leverage — so this is a real distinction, not a label.
    """
    return live_account_options(
        "CRYPTO",
        symbols=symbols,
        account_model="usdt_crypto_linear_perp",
        asset_class="crypto_linear_perp",
        **extra,
    )
