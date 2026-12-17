from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_cold_start_benchmark_separates_required_phases_without_eager_engine_import() -> None:
    source = (ROOT / "scripts/benchmark_cold_start.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_level_imports = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert "photontest" not in top_level_imports
    for field in (
        "public_import",
        "driver_import",
        "engine_initialization",
        "compile",
        "first_run",
        "warm_run",
        "peak_rss_mb",
        "process_id",
        "distinct_processes",
    ):
        assert f'"{field}"' in source
    assert 'default=3' in source
    assert 'subprocess.run' in source
