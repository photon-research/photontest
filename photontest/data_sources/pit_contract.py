"""Structural validation for portable point-in-time equities datasets.

The validator proves shape, provenance binding, and an explicit membership
contract. It deliberately does not certify a provider's historical truth or
infer that a dataset is survivorship-free.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from photontest.data_identity import canonical_json_bytes

PIT_CONTRACT_SCHEMA_VERSION = 1
REQUIRED_SIDECAR_FIELDS = (
    "schema_version",
    "dataset_sha256",
    "data_source_id",
    "price_source",
    "price_revision",
    "membership_source",
    "membership_revision",
    "adjustment_policy",
    "applies_separate_corporate_actions",
    "calendar",
    "timezone",
    "membership_announcement_convention",
    "membership_effective_date_convention",
    "as_of",
    "built_at",
    "delisted_history",
    "missing_row_semantics",
    "membership_column",
    "membership_policy",
)
ALLOWED_ADJUSTMENT_POLICIES = {
    "adjusted_no_separate_actions",
}
UNBOUND_ADJUSTMENT_POLICIES = {"unadjusted_with_separate_actions"}


@dataclass(frozen=True)
class ValidationIssue:
    level: str
    code: str
    message: str


@dataclass
class PitValidationReport:
    dataset_path: str
    sidecar_path: str
    dataset_sha256: str = ""
    sidecar_sha256: str = ""
    row_count: int = 0
    symbol_count: int = 0
    status: str = "FAIL"
    issues: list[ValidationIssue] = field(default_factory=list)
    sidecar: dict[str, Any] = field(default_factory=dict)
    quality_summary: dict[str, Any] = field(default_factory=dict)

    def add(self, level: str, code: str, message: str) -> None:
        self.issues.append(ValidationIssue(level.upper(), code, message))

    def finalize(self) -> "PitValidationReport":
        levels = {issue.level for issue in self.issues}
        self.status = (
            "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"
        )
        return self

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["contract_schema_version"] = PIT_CONTRACT_SCHEMA_VERSION
        return payload

    def data_identity(self) -> dict[str, Any]:
        if self.status == "FAIL":
            raise ValueError(
                "A failing PIT validation report cannot produce validated identity"
            )
        payload = {
            "schema": "pit_equities_data_identity_v1",
            "data_source_identity": self.sidecar["data_source_id"],
            "dataset_sha256": self.dataset_sha256,
            "sidecar_sha256": self.sidecar_sha256,
            "validator_result": self.status,
            "quality_label": "validated_pit_membership",
            "membership_column": self.sidecar["membership_column"],
            "membership_policy": self.sidecar["membership_policy"],
            "adjustment_policy": self.sidecar["adjustment_policy"],
            "applies_separate_corporate_actions": self.sidecar[
                "applies_separate_corporate_actions"
            ],
            "price_source": self.sidecar["price_source"],
            "price_revision": self.sidecar["price_revision"],
            "as_of": self.sidecar["as_of"],
        }
        payload["identity_sha256"] = hashlib.sha256(
            canonical_json_bytes(payload)
        ).hexdigest()
        return payload


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError("PIT datasets must be CSV or parquet")


def _date_symbol_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if {"date", "symbol"}.issubset(frame.columns):
        return frame.copy()
    if isinstance(frame.index, pd.MultiIndex) and {"date", "symbol"}.issubset(
        frame.index.names
    ):
        return frame.reset_index()
    raise ValueError(
        "dataset must expose date and symbol as columns or named MultiIndex levels"
    )


def _contains_secret_material(value: Any, parent_key: str = "") -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if any(
                token in normalized
                for token in ("password", "secret", "api_key", "access_token")
            ):
                return True
            if _contains_secret_material(item, normalized):
                return True
    elif isinstance(value, list):
        return any(_contains_secret_material(item, parent_key) for item in value)
    elif isinstance(value, str) and "://" in value:
        tail = value.split("://", 1)[1]
        if "@" in tail or any(
            token in value.lower() for token in ("token=", "key=", "secret=")
        ):
            return True
    return False


def validate_pit_equities_dataset(
    dataset_path: str | Path,
    sidecar_path: str | Path | None = None,
) -> PitValidationReport:
    dataset = Path(dataset_path)
    sidecar = Path(sidecar_path) if sidecar_path else dataset.with_suffix(".pit.json")
    report = PitValidationReport(str(dataset), str(sidecar))

    if not dataset.is_file():
        report.add("FAIL", "dataset_missing", f"Dataset not found: {dataset}")
        return report.finalize()
    if not sidecar.is_file():
        report.add("FAIL", "sidecar_missing", f"PIT sidecar not found: {sidecar}")
        return report.finalize()

    report.dataset_sha256 = sha256_file(dataset)
    report.sidecar_sha256 = sha256_file(sidecar)
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.add("FAIL", "sidecar_invalid_json", str(exc))
        return report.finalize()
    if not isinstance(metadata, dict):
        report.add("FAIL", "sidecar_not_object", "PIT sidecar must be a JSON object")
        return report.finalize()
    report.sidecar = metadata

    for name in REQUIRED_SIDECAR_FIELDS:
        if name not in metadata or (
            name != "applies_separate_corporate_actions"
            and metadata[name] in (None, "")
        ):
            report.add(
                "FAIL", "missing_provenance", f"Missing required sidecar field: {name}"
            )
    if report.issues:
        return report.finalize()
    if metadata["schema_version"] != PIT_CONTRACT_SCHEMA_VERSION:
        report.add(
            "FAIL", "unsupported_schema", "Unsupported PIT sidecar schema_version"
        )
    if str(metadata["dataset_sha256"]).lower() != report.dataset_sha256:
        report.add(
            "FAIL", "dataset_hash_mismatch", "Dataset SHA-256 does not match sidecar"
        )
    if metadata["membership_policy"] != "explicit_entry_gate":
        report.add(
            "FAIL", "membership_policy", "membership_policy must be explicit_entry_gate"
        )
    if metadata["missing_row_semantics"] != "unknown_not_false":
        report.add(
            "FAIL",
            "missing_row_semantics",
            "missing rows must be declared unknown_not_false",
        )
    adjustment = str(metadata["adjustment_policy"])
    if adjustment in UNBOUND_ADJUSTMENT_POLICIES:
        report.add(
            "FAIL",
            "unbound_corporate_action_artifact",
            "Raw-price PIT data is unsupported until its separate corporate-action "
            "artifact is identity-bound to the run",
        )
    elif adjustment not in ALLOWED_ADJUSTMENT_POLICIES:
        report.add(
            "FAIL", "adjustment_policy", "Adjustment policy is unsupported or ambiguous"
        )
    separate_actions_value = metadata.get("applies_separate_corporate_actions")
    separate_actions_valid = type(separate_actions_value) is bool
    if not separate_actions_valid:
        report.add(
            "FAIL",
            "invalid_corporate_action_flag",
            "applies_separate_corporate_actions must be a JSON Boolean",
        )
    separate_actions = (
        separate_actions_value if separate_actions_valid else None
    )
    if adjustment == "adjusted_no_separate_actions" and separate_actions is True:
        report.add(
            "FAIL",
            "double_corporate_actions",
            "Adjusted prices cannot also apply separate actions",
        )
    if _contains_secret_material(metadata):
        report.add(
            "FAIL",
            "secret_material",
            "Sidecar contains credential-like keys or secret URL material",
        )
    for timestamp_name in ("as_of", "built_at"):
        try:
            datetime.fromisoformat(str(metadata[timestamp_name]).replace("Z", "+00:00"))
        except ValueError:
            report.add(
                "FAIL", "invalid_timestamp", f"{timestamp_name} must be ISO-8601"
            )

    try:
        frame = _date_symbol_frame(_load_dataset(dataset))
    except Exception as exc:
        report.add("FAIL", "dataset_unreadable", str(exc))
        return report.finalize()

    report.row_count = len(frame)
    report.symbol_count = (
        int(frame["symbol"].nunique(dropna=True)) if "symbol" in frame else 0
    )
    required_columns = {
        "date",
        "symbol",
        "O",
        "H",
        "L",
        "C",
        "V",
        str(metadata["membership_column"]),
    }
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        report.add(
            "FAIL", "missing_columns", f"Missing required columns: {', '.join(missing)}"
        )
        return report.finalize()
    if frame[["date", "symbol"]].isna().any().any():
        report.add("FAIL", "null_key", "date and symbol must be non-null")
    parsed_dates = pd.to_datetime(frame["date"], errors="coerce", utc=False)
    if parsed_dates.isna().any():
        report.add("FAIL", "invalid_date", "date contains invalid or null values")
    if frame.duplicated(["date", "symbol"]).any():
        report.add(
            "FAIL", "duplicate_key", "Duplicate (date, symbol) rows are not allowed"
        )
    membership = frame[str(metadata["membership_column"])]
    if membership.isna().any() or not is_bool_dtype(membership.dtype):
        report.add(
            "FAIL",
            "invalid_membership",
            "Membership must be an explicit non-null boolean column",
        )
    for column in ("O", "H", "L", "C", "V"):
        if not is_numeric_dtype(frame[column].dtype):
            report.add("FAIL", "invalid_ohlcv", f"{column} must be numeric")
    numeric = frame[["O", "H", "L", "C", "V"]].apply(pd.to_numeric, errors="coerce")
    finite = numeric.map(lambda value: math.isfinite(float(value)))
    if not finite.all().all():
        report.add("FAIL", "nonfinite_ohlcv", "OHLCV values must be finite")
    if (numeric[["O", "H", "L", "C"]] <= 0).any().any():
        report.add("FAIL", "nonpositive_price", "OHLC prices must be positive")
    if (numeric["V"] < 0).any():
        report.add("FAIL", "negative_volume", "Volume must be non-negative")
    inconsistent = (numeric["H"] < numeric[["O", "L", "C"]].max(axis=1)) | (
        numeric["L"] > numeric[["O", "H", "C"]].min(axis=1)
    )
    if inconsistent.any():
        report.add("FAIL", "ohlc_inconsistent", "High/low do not contain O/C/L/H")
    ordered = frame.assign(__pit_date=parsed_dates)
    if any(
        not group["__pit_date"].is_monotonic_increasing
        for _, group in ordered.groupby("symbol", sort=False)
    ):
        report.add(
            "FAIL", "nonmonotonic_dates", "Dates must be monotonic within each symbol"
        )
    union_dates = set(parsed_dates.dropna())
    missing_by_symbol = {
        str(symbol): len(union_dates - set(group["__pit_date"].dropna()))
        for symbol, group in ordered.groupby("symbol", sort=True)
    }
    ordered = ordered.assign(__pit_close=numeric["C"].to_numpy())
    close_ratio = (
        ordered.groupby("symbol", sort=False)["__pit_close"].pct_change() + 1.0
    )
    split_suspicions = int(((close_ratio >= 1.8) | (close_ratio <= (1 / 1.8))).sum())
    extreme_moves = int(((close_ratio - 1.0).abs() >= 0.50).sum())
    volume_median = numeric["V"].where(numeric["V"] != 0).median()
    extreme_volume_rows = int(
        (numeric["V"] > float(volume_median) * 50.0).sum()
        if pd.notna(volume_median) and float(volume_median) > 0
        else 0
    )
    report.quality_summary = {
        "coverage_missing_rows_by_symbol": missing_by_symbol,
        "coverage_missing_row_count": sum(missing_by_symbol.values()),
        "split_ratio_warning_threshold": 1.8,
        "split_or_corporate_action_suspicion_count": split_suspicions,
        "extreme_return_warning_threshold": 0.50,
        "extreme_price_move_count": extreme_moves,
        "extreme_volume_multiple_threshold": 50.0,
        "extreme_volume_row_count": extreme_volume_rows,
    }
    if split_suspicions:
        report.add(
            "WARN",
            "corporate_action_anomaly",
            "Large adjacent close ratios may indicate an unhandled split or corporate action",
        )
    if extreme_moves:
        report.add(
            "WARN",
            "extreme_price_move",
            "Extreme adjacent close returns exceed the declared heuristic threshold",
        )
    if extreme_volume_rows:
        report.add(
            "WARN",
            "extreme_volume_outlier",
            "Volume exceeds the declared multiple of the dataset median",
        )
    if str(metadata["delisted_history"]).strip().lower() in {
        "false",
        "none",
        "not_included",
        "unknown",
    }:
        report.add(
            "WARN",
            "delisted_coverage_unverified",
            "Declared delisted-history coverage is incomplete or unknown",
        )

    return report.finalize()


__all__ = [
    "PIT_CONTRACT_SCHEMA_VERSION",
    "PitValidationReport",
    "ValidationIssue",
    "sha256_file",
    "validate_pit_equities_dataset",
]
