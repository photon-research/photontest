"""Asserts the live_* extras are composed (no duplicated dep block) and names preserved."""
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
BASE_BLOCK = {"fastapi", "uvicorn", "httpx", "pyyaml"}
CORE_CALENDAR = "pandas-market-calendars"


def _extras() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)["project"]["optional-dependencies"]


def _core_dependencies() -> set:
    with PYPROJECT.open("rb") as fh:
        return _pkg_names(tomllib.load(fh)["project"]["dependencies"])


def _pkg_names(dep_strings) -> set:
    # crude PEP 508 name extraction: drop self-refs (photontest[...]) and version specs
    out = set()
    for d in dep_strings:
        if d.startswith("photontest["):
            continue
        name = d.split(";")[0].split(">")[0].split("=")[0].split("<")[0].split("[")[0].strip()
        out.add(name)
    return out


def _resolve_self_refs(extras: dict, name: str, _seen=None) -> set:
    """Transitively resolve `photontest[...]` self-references to leaf package names."""
    _seen = _seen or set()
    if name in _seen:
        return set()
    _seen.add(name)
    out = set()
    for d in extras.get(name, []):
        if d.startswith("photontest["):
            inner = d[len("photontest["):].rstrip("]").split(",")
            for sub in inner:
                out |= _resolve_self_refs(extras, sub.strip(), _seen)
        else:
            out.add(d.split(";")[0].split(">")[0].split("=")[0].split("<")[0].split("[")[0].strip())
    return out


def test_public_extra_names_preserved():
    extras = _extras()
    for name in ("dev", "gui", "mcp", "plot", "notebook",
                 "live_core", "live", "live_alpaca", "live_photonoms",
                 "live_crypto", "live_all",
                 "crypto", "telegram", "email", "live_notifications"):
        assert name in extras, f"public extra '{name}' must remain installable"


def test_live_core_is_the_single_base_block():
    extras = _extras()
    assert BASE_BLOCK.issubset(_pkg_names(extras["live_core"]))
    assert CORE_CALENDAR in _core_dependencies()


def test_leaf_broker_extras_compose_live_core_directly():
    # Only the THREE leaf broker extras compose live_core directly and must not
    # re-list the base block. live_all/live compose these leaves transitively.
    extras = _extras()
    for broker in ("live_alpaca", "live_photonoms", "live_crypto"):
        direct = _pkg_names(extras[broker])
        assert not (BASE_BLOCK & direct), (
            f"'{broker}' re-lists the base block instead of composing live_core"
        )
        joined = " ".join(extras[broker])
        assert "photontest[live_core" in joined, (
            f"'{broker}' must compose live_core via self-reference"
        )


def test_broker_extras_compose_single_package_aliases():
    # Spec 6.E: single-package aliases are the single source of each broker dep.
    extras = _extras()
    # The crypto alias holds the broker package; live_crypto composes it.
    assert "ccxt" in _pkg_names(extras["crypto"])
    assert "photonoms" in _resolve_self_refs(extras, "live_photonoms")
    # The direct IBKR adapter was removed (IBKR goes through PhotonOMS): no ib_async extra.
    assert "ibkr" not in extras and "live_ibkr" not in extras
    assert "ccxt" in _resolve_self_refs(extras, "live_crypto")
    assert "alpaca-py" in _resolve_self_refs(extras, "live_alpaca")
    # No leaf broker re-declares the broker package both directly AND via an alias.


def test_live_all_resolves_to_base_plus_all_brokers_plus_telegram():
    extras = _extras()
    names = _resolve_self_refs(extras, "live_all")
    assert BASE_BLOCK.issubset(names)
    assert {"alpaca-py", "ccxt"}.issubset(names)
    assert "photonoms" not in names  # not on PyPI; installed explicitly
    assert "python-telegram-bot" in names


def test_live_is_alias_of_live_alpaca():
    extras = _extras()
    # 'live' historically == 'live_alpaca'; keep that contract via composition.
    assert extras["live"] == ["photontest[live_alpaca]"]


def test_live_notifications_composes_aliases():
    extras = _extras()
    assert extras["live_notifications"] == ["photontest[telegram,email]"]
