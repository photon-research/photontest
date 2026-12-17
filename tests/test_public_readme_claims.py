"""Public product claims in the README and the shipped guides stay honest."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_AUTHORITIES = (
    "README.md",
    "docs/CURRENT_DOCUMENT_MAP.md",
    "docs/reference/REALTEST_COMPATIBILITY.md",
)


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _normalized(path: str) -> str:
    return " ".join(_read(path).split())


def test_readme_does_not_make_blanket_lifecycle_realtime_or_parity_claims():
    readme = _readme()

    forbidden = [
        "covers the full lifecycle from strategy idea to live trading",
        "Signal parity is guaranteed by construction",
        "Strategies written for RealTest work directly",
        "same strategy expressions power bounded live workflows on Alpaca, IBKR, and named CCXT cohorts",
    ]
    for phrase in forbidden:
        assert phrase not in readme

    assert "cover a documented subset" in readme
    assert "PhotonLive Pro, sold separately" in " ".join(readme.split())


def test_readme_routes_public_readers_to_shipped_guides():
    readme = _readme()

    assert "/docs/LIMITATIONS.md)" in readme
    # Live trading is PhotonLive Pro: named in the README, its docs ship with it.
    assert "PhotonLive Pro" in readme
    assert "docs/" + "dev/" not in readme  # split so the export does not read it as a link to that folder
    assert "tests/fixtures/" not in readme
    # The README is also the PyPI page, so its links into this repository are absolute and must still resolve here.
    assert not re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", readme), "relative links break on PyPI"
    repo = r"https://(?:github\.com/photon-research/photontest/blob|raw\.githubusercontent\.com/photon-research/photontest)/main/"
    targets = re.findall(r"\]\(" + repo + r"([^)#]+)(?:#[^)]*)?\)", readme)
    assert targets
    for target in targets:
        assert (ROOT / target).exists(), f"README links to {target}, which is not in this repository"


def test_non_historical_strategy_docs_do_not_reintroduce_stage8_stale_claims():
    paths = [
        "docs/CURRENT_DOCUMENT_MAP.md",
    ]
    forbidden = [
        "There is no LICENSE",
        "No license.",
        "live daemon is coupled to the GUI",
        "absent from PhotonDesk",
        "Signal parity is guaranteed",
        "full lifecycle from strategy idea to live trading",
        "Strategies written for RealTest work directly",
        "determinism/lookahead gates are not yet CI-enforced",
        "Two-GUI path",
        "overfitting **GATE** is not wired",
        "there is **no Reality Check / SPA**",
        "live **ops** (systemd/Docker/auto-restart) are missing",
        "systemd/Docker/auto-restart live ops are missing",
        "research overfitting **gate**, PIT equities data, live ops + mainnet track-record",
    ]

    for path in paths:
        text = _read(path)
        for phrase in forbidden:
            assert phrase not in text, f"{path} reintroduced stale claim: {phrase!r}"


def test_public_realtest_overview_stays_bounded() -> None:
    text = _read("docs/reference/REALTEST_COMPATIBILITY.md")
    lowered = text.lower()

    forbidden = [
        "source-compatible parity is guaranteed",
        "guarantees source-compatible parity",
        "every realtest strategy copies over unchanged.",
        "every compatibility path is direct.",
    ]
    for phrase in forbidden:
        assert phrase not in lowered

    required = [
        "broad RealTest-facing compatibility, but not blanket source-compatible parity",
        "Do not treat one convenience feature, importer rewrite, or legacy helper bridge as proof",
        "bounded audited subsets rather than broad family-wide promotion",
    ]
    for phrase in required:
        assert phrase in text


def test_readme_exposes_asset_class_boundaries() -> None:
    readme = _read("README.md")

    assert "## Current limits" in readme
    assert "equities and ETFs are the simplest starting point" in readme
    assert "Futures, crypto and intraday" in readme
    assert "remain unsupported or incomplete" in readme


def test_historical_overview_has_current_authority_routing() -> None:
    overview = _normalized("docs/PHOTONTEST_COMPREHENSIVE_OVERVIEW.md")

    assert "Status note (2026-07-17)" in overview
    assert "historical claims below are not current product claims" in overview.lower()


def test_current_authorities_do_not_make_blanket_compatibility_claims() -> None:
    forbidden = (
        "full realtest compatibility",
        "full realtest syntax compatibility",
        "95%+ complete",
        "complete multi-asset live platform",
    )

    for path in PUBLIC_AUTHORITIES:
        lowered = _read(path).lower()
        for phrase in forbidden:
            assert phrase not in lowered, f"{path} contains {phrase!r}"
