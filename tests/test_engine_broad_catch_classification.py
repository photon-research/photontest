from pathlib import Path

from tools.check_engine_broad_catches import check
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.bookkeeping  # a derived file or hand list is behind: python tools/refresh_generated.py
def test_engine_broad_catches_match_function_body_hash_classification() -> None:
    errors = check(
        ROOT / "photontest" / "engine",
        ROOT / "tools" / "engine_broad_catch_classification.txt",
        repo=ROOT,
    )
    assert errors == []


def test_new_or_changed_broad_catch_fails_closed(tmp_path: Path) -> None:
    engine = tmp_path / "photontest" / "engine"
    engine.mkdir(parents=True)
    (engine / "sample.py").write_text(
        "try:\n    work()\nexcept Exception:\n    fallback()\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("", encoding="utf-8")

    errors = check(engine, manifest, repo=tmp_path)

    assert len(errors) == 1
    assert errors[0].startswith("photontest/engine/sample.py::<module>::")
    assert errors[0].endswith("unclassified broad_exception")
