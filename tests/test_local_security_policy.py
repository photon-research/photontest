from pathlib import Path

import pytest

from photontest.local_security import LocalCapabilityPolicy, resolve_within_roots


def test_local_capability_policy_requires_token_host_and_valid_optional_origin() -> None:
    policy = LocalCapabilityPolicy(
        capability="secret",
        allowed_hosts={"127.0.0.1:8765"},
        allowed_origins={"http://127.0.0.1:3201"},
    )

    assert policy.allows(
        supplied_capability="secret",
        host="127.0.0.1:8765",
        origin=None,
    )
    assert policy.allows(
        supplied_capability="secret",
        host="127.0.0.1:8765",
        origin="http://127.0.0.1:3201",
    )
    assert not policy.allows(
        supplied_capability=None,
        host="127.0.0.1:8765",
        origin=None,
    )
    assert not policy.allows(
        supplied_capability="secret",
        host="evil.invalid",
        origin=None,
    )
    assert not policy.allows(
        supplied_capability="secret",
        host="127.0.0.1:8765",
        origin="http://evil.invalid",
    )


def test_resolve_within_roots_refuses_traversal_and_symlink_escape(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    inside = allowed / "data.csv"
    inside.write_text("x\n1\n", encoding="utf-8")
    secret = outside / "secret.csv"
    secret.write_text("x\n2\n", encoding="utf-8")
    (allowed / "escape.csv").symlink_to(secret)

    assert resolve_within_roots(inside, [allowed]) == inside.resolve()
    with pytest.raises(ValueError, match="configured roots"):
        resolve_within_roots(allowed / ".." / "outside" / "secret.csv", [allowed])
    with pytest.raises(ValueError, match="configured roots"):
        resolve_within_roots(allowed / "escape.csv", [allowed])
