from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def test_readme_links_selector_first_entry_docs():
    readme = _read("README.md")

    assert "/docs/guides/SELECTOR_FIRST_GUIDE.md)" in readme
    guide = _read("docs/guides/SELECTOR_FIRST_GUIDE.md")
    assert "docs/guides/SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md" in guide
    assert "docs/data/SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md" in guide
    assert "docs/guides/SELECTOR_FIRST_OPERATOR_INSPECTION.md" in guide


def test_current_document_map_routes_selector_first_supporting_docs():
    doc_map = _read("docs/CURRENT_DOCUMENT_MAP.md")

    assert "SELECTOR_FIRST_GUIDE.md" in doc_map
    assert "SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md" in doc_map
    assert "SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md" in doc_map
    assert "SELECTOR_FIRST_OPERATOR_INSPECTION.md" in doc_map
    assert "single public" in doc_map
    assert "syntax authority" in doc_map


def test_selector_first_quick_reference_keeps_dsl_boundary_explicit():
    quick_ref = _read("docs/guides/SELECTOR_FIRST_BOUNDED_WORKFLOW_QUICK_REFERENCE.md")

    assert "DSL_REFERENCE.md" in quick_ref
    assert "single public DSL authority" in quick_ref
    assert "SelectedToday" in quick_ref
    assert "SelectionScore" in quick_ref
    assert "SelectionRank" in quick_ref
    assert "EligibleToday" in quick_ref


def test_extended_hours_recipe_names_reproducibility_contract():
    recipe = _read("docs/data/SELECTOR_FIRST_EXTENDED_HOURS_RECIPE.md")

    assert "flexdata" in recipe
    assert "AAPL" in recipe
    assert "NVDA" in recipe
    assert "2024-07-08" in recipe
    assert "2024-07-19" in recipe
    assert "sync=False" in recipe
    assert "09:29" in recipe


def test_operator_guide_documents_preview_vs_frozen_split():
    operator_guide = _read("docs/guides/SELECTOR_FIRST_OPERATOR_INSPECTION.md")

    assert "GET /deployments/{id}/snapshot" in operator_guide
    assert "GET /runs/{id}" in operator_guide
    assert "non-frozen" in operator_guide
    assert "frozen" in operator_guide
    assert "get_run_result_summary" in operator_guide
