from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_metric_examples_use_shipped_units_and_names() -> None:
    quick_start = _read("docs/guides/QUICK_START.md")
    metrics_reference = _read("docs/reference/METRICS_README.md")

    assert "metrics['MaxDD']:.2%" not in quick_start
    assert "metrics['MaxDD']:.2f}%" in quick_start
    assert "metrics['MaxDD']:.2%" not in metrics_reference
    assert "metrics['MaxDD']:.2f}%" in metrics_reference
    assert "`ROR` is the annualized return" in quick_start


def test_documented_metric_rendering_matches_runtime_contract() -> None:
    from photontest.metrics import calculate_metrics

    metrics = calculate_metrics(
        {
            "trades": [],
            "equity_curve": [100_000, 110_000, 105_000],
            "initial_capital": 100_000,
            "final_equity": 105_000,
        }
    )

    assert metrics["MaxDD"] == pytest.approx(100 * (1 - 105_000 / 110_000))
    assert f"{metrics['MaxDD']:.1f}%" == "4.5%"
    assert "ROR" in metrics
    assert "CAGR" not in metrics


def test_current_docs_do_not_advertise_removed_legacy_imports_or_commands() -> None:
    current_docs = [
        "README.md",
        "SETUP.md",
        "docs/reference/METRICS_README.md",
        "docs/guides/migration/LEGACY_PORTFOLIO_NAMESPACE_MIGRATION.md",
    ]
    combined = "\n".join(_read(path) for path in current_docs)

    assert "from photontest.legacy" not in combined
    assert "Use `photontest.legacy" not in combined
    assert "photontest.legacy.portfolio.run_backtest_portfolio" not in combined
    assert not re.search(r"(?m)^\s*photontest-gui\s*$", combined)
    assert "Engine: v1       # explicit V1" not in _read(
        "docs/reference/ENGINE_OPTIONS_QUICK_REF.md"
    )


def test_install_and_mcp_commands_match_distribution_boundaries() -> None:
    setup = _read("SETUP.md")
    readme = _read("README.md")

    # Live trading is a separate product: named, but not installed from here.
    assert "PhotonLive Pro" in setup and "PhotonLive Pro" in readme
    assert "free 30-day trial" in readme
    assert "photontest-example research-journey" in setup
    assert "python examples/public_research_journey.py" not in setup

    for text in (setup, readme):
        for line in text.splitlines():
            if "photontest-mcp --http" in line and not line.lstrip().startswith("#"):
                assert "PHOTONTEST_MCP_TOKEN=" in line
                assert "--token" not in line
