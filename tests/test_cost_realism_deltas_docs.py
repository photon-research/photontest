"""Guard: the cost-realism options named in the reference docs exist in the engine."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUICK_REF_REL = "docs/reference/ENGINE_OPTIONS_QUICK_REF.md"
DSL_REF_REL = "docs/reference/DSL_REFERENCE.md"
OPTIONS_REL = "photontest/engine/options.py"

# Every option name the docs introduce in this wave (cased aliases + snake-case targets).
DOCUMENTED_OPTION_KEYS = [
    "AccountType",
    "MarginIntPct",
    "CashIntPct",
    "ShortLoanIntPct",
    "ShortPrcdsIntPct",
    "account_interest_model",
    "account_ledger_audit",
    "cash_interest_rate_annual",
    "margin_interest_rate_annual",
    "short_borrow_interest_rate_annual",
    "short_proceeds_interest_rate_annual",
    "FuturesMargin",
    "futures_margin",
    "maintenance_margin_frac",
    "maintenance_action_mode",
    "maintenance_max_attempts",
    "PointValue",
    "point_value",
    "TickSize",
    "tick_size",
    "RollCostBps",
    "roll_cost_bps",
    "volume_overflow_remainder_policy",
    "impact_model",
    "impact_model_coef",
]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_documented_option_keys_all_exist_in_options_module() -> None:
    """No doc may name a non-existent key; cased aliases must be in _PHOTON_ALLOWED_KEYS."""
    options_src = _read(OPTIONS_REL)
    m = re.search(r"_PHOTON_ALLOWED_KEYS[^{]*\{(.*?)\}", options_src, re.S)
    assert m, "could not find _PHOTON_ALLOWED_KEYS set literal in options.py"
    allowed_body = m.group(1)
    for key in DOCUMENTED_OPTION_KEYS:
        assert key in options_src, f"doc names a key absent from options.py: {key!r}"
        assert (
            f'"{key}"' in allowed_body or f"'{key}'" in allowed_body
        ), f"key not in _PHOTON_ALLOWED_KEYS: {key!r}"


def test_quick_ref_documents_the_new_cost_realism_options() -> None:
    quick_ref = _read(QUICK_REF_REL)
    for key in DOCUMENTED_OPTION_KEYS:
        assert key in quick_ref, f"ENGINE_OPTIONS_QUICK_REF.md missing option: {key!r}"
    # RT-cased <-> snake mapping note must be present (PointValue<->point_value etc.).
    assert "point_value" in quick_ref and "PointValue" in quick_ref
    # RealTest aliases select the balance path; position financing has its own keys.
    lowered = quick_ref.lower()
    assert "365.25" in lowered
    assert "entry" in lowered
    assert "balances_v1" in quick_ref
    # impact library names.
    assert "linear" in lowered and "sqrt" in lowered


def test_dsl_reference_documents_rt_compat_cost_options() -> None:
    dsl = _read(DSL_REF_REL)
    for key in ["PointValue", "TickSize", "RollCostBps", "FuturesMargin", "AccountType", "MarginIntPct", "ShortLoanIntPct"]:
        assert key in dsl, f"DSL_REFERENCE.md missing RT-compat option: {key!r}"
    # CashIntPct/ShortPrcdsIntPct must be noted as accepted-but-not-accrued.
    assert "CashIntPct" in dsl and "ShortPrcdsIntPct" in dsl


def test_roll_reference_docs_distinguish_legacy_alias_from_pc2_path() -> None:
    quick_ref = _read(QUICK_REF_REL)
    dsl_ref = _read(DSL_REF_REL)
    for document in (quick_ref, dsl_ref):
        assert "synthetic_notional_bps" in document
        assert "observed_complete" in document
        assert "3.4.b" in document
    assert "3.4.b OPEN" not in dsl_ref
    assert "roll-DATE detection is a larger follow-on" not in quick_ref
