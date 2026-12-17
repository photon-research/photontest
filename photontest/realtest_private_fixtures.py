from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PRIVATE_REALTEST_FIXTURE_ENV = "PHOTONTEST_PRIVATE_REALTEST_FIXTURE"


@dataclass(frozen=True, slots=True)
class PrivateRealTestFixturePolicy:
    enabled: bool
    path: Path | None
    reason: str


def resolve_private_realtest_fixture() -> PrivateRealTestFixturePolicy:
    raw_path = os.environ.get(PRIVATE_REALTEST_FIXTURE_ENV)
    if not raw_path:
        return PrivateRealTestFixturePolicy(False, None, "private lane not requested")

    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"{PRIVATE_REALTEST_FIXTURE_ENV} is set but fixture is missing: {path}"
        )

    return PrivateRealTestFixturePolicy(True, path, "private lane requested")
