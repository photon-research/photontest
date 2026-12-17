from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DOC = ROOT / "docs" / "guides" / "migration" / "DSL_REALTEST_MIGRATION_EXAMPLES.md"


def test_migration_examples_cover_stage8_realtest_wedge_patterns() -> None:
    doc = EXAMPLES_DOC.read_text(encoding="utf-8")

    required_sections = (
        "### Broad `S.*` State Migration",
        "### `Extern()` Migration Examples",
        "### Full-Universe Rank Recipe",
        "### `Ref()` Migration Examples",
        "### Orders Mode / Tomorrow's Orders",
    )
    for section in required_sections:
        assert section in doc

    required_anchors = (
        "photontest rt-audit",
        "`S.M2M`",
        "`S.WinPct`",
        "`Extern(@Leader, FillPrice > 0)`",
        "`live-rejected`",
        "`MarketCapRank_full`",
        "`VolRank_full`",
        "`Ref(C, 1)`",
        "`C[1]`",
        "RealTest `Orders:`",
        "photontest-live tomorrow-orders",
        "without starting the daemon",
        "not translate RealTest `Orders:` source",
    )
    for anchor in required_anchors:
        assert anchor in doc
