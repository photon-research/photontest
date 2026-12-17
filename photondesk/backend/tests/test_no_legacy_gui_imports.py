"""Guard that PhotonDesk never reintroduces imports from the removed NiceGUI package."""

from __future__ import annotations

import ast
import pathlib

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent / "photondesk"

LEGACY_PREFIX = "photontest_gui"
CANONICAL_HINT = "photontest.app_services"


def _legacy_imports(path: pathlib.Path) -> list[tuple[int, str]]:
    """Import statements referencing the removed legacy package, with line numbers."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == LEGACY_PREFIX or module.startswith(f"{LEGACY_PREFIX}."):
                found.append((node.lineno, f"from {module} import ..."))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == LEGACY_PREFIX or alias.name.startswith(f"{LEGACY_PREFIX}."):
                    found.append((node.lineno, f"import {alias.name}"))
    return found


def _python_sources() -> list[pathlib.Path]:
    return sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def test_sources_exist_to_scan() -> None:
    assert _python_sources(), f"no sources found under {PACKAGE_ROOT}"


def test_photondesk_does_not_import_the_legacy_gui_package() -> None:
    offenders: list[str] = []
    for path in _python_sources():
        for lineno, statement in _legacy_imports(path):
            offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{lineno}: {statement}")
    assert not offenders, (
        "PhotonDesk must import "
        f"{CANONICAL_HINT}.* directly; imports from removed package {LEGACY_PREFIX} "
        "are invalid:\n  "
        + "\n  ".join(offenders)
    )




