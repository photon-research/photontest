"""Asserts pyproject.toml carries the OWNER-APPROVED, exact distribution metadata.

The _OWNER_* constants below are filled from the owner-decision block in Task 4.
Tests assert exact equality, not shape — fake/placeholder metadata must fail.
"""
import json
import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
SERVER_JSON = PYPROJECT.parent / "server.json"

# --- OWNER-APPROVED VALUES (fill from Task 4 owner-decision block) ---
# Resolved from authoritative repo facts (not planner invention):
#   name/email  -> git config user.name / user.email (same identity already used as
#                  Licensor in the committed BSL LICENSE, Task 2)
#   repo URL    -> the configured git remote origin (photon-research/photontest)
#   version     -> current release version
_OWNER_AUTHOR_NAME = "Photon Research"
_OWNER_AUTHOR_EMAIL = "photonresearchhq@gmail.com"
_OWNER_REPO_URL = "https://github.com/photon-research/photontest"
_OWNER_HOMEPAGE_URL = "https://photonresearch.dev/photontest"
_OWNER_VERSION = "0.11.0.post1"
# ---------------------------------------------------------------------


def _project() -> dict:
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)["project"]


def test_owner_values_are_resolved():
    # Guard against shipping the plan's placeholders.
    for v in (_OWNER_AUTHOR_NAME, _OWNER_AUTHOR_EMAIL, _OWNER_REPO_URL, _OWNER_HOMEPAGE_URL, _OWNER_VERSION):
        assert "<OWNER:" not in v, "fill _OWNER_* with owner-approved values before running"


def test_license_is_mit_spdx():
    assert _project().get("license") == "MIT"  # PEP 639 SPDX string (setuptools>=77)


def test_authors_are_exact_owner_values():
    a = _project()["authors"][0]
    assert a.get("name") == _OWNER_AUTHOR_NAME
    assert a.get("email") == _OWNER_AUTHOR_EMAIL


def test_classifiers_declare_license_and_audience():
    proj = _project()
    cls = proj["classifiers"]
    # PEP 639 (setuptools>=77) supersedes the `License :: OSI Approved :: MIT License`
    # trove classifier with the SPDX `license` expression and FORBIDS shipping both
    # together (setuptools raises InvalidConfigError at build time). The license is
    # therefore asserted via the SPDX expression, not the deprecated classifier.
    assert proj.get("license") == "MIT"
    assert not any(c.startswith("License ::") for c in cls), (
        "PEP 639 forbids the deprecated License trove classifier alongside the SPDX "
        "`license` expression"
    )
    assert any(c.startswith("Programming Language :: Python :: 3") for c in cls)
    assert any(c.startswith("Intended Audience") for c in cls)


def test_urls_are_exact_owner_repo():
    urls = _project()["urls"]
    for key in ("Homepage", "Documentation", "Repository"):
        assert key in urls
    assert urls["Repository"] == _OWNER_REPO_URL
    assert urls["Homepage"] == _OWNER_HOMEPAGE_URL  # the product page; the repo stays Repository


def test_version_is_exact_owner_value_and_pep440():
    v = _project()["version"]
    assert v == _OWNER_VERSION, "version must match the owner-approved release version"
    assert re.match(r"^\d+\.\d+\.\d+(\.post\d+|[abrc].*)?$", v), f"non-PEP440 version: {v}"


def test_mcp_registry_entry_matches_the_package_and_its_readme():
    # The release workflow publishes server.json to the MCP Registry after the PyPI upload. The registry checks the
    # PyPI long description (README.md) of exactly this version for "mcp-name: <server name>".
    server = json.loads(SERVER_JSON.read_text(encoding="utf-8"))
    package = server["packages"][0]
    assert package["registryType"] == "pypi" and package["identifier"] == _project()["name"]
    assert server["version"] == package["version"] == _project()["version"]
    readme = (PYPROJECT.parent / _project()["readme"]).read_text(encoding="utf-8")
    assert re.search(rf"mcp-name: {re.escape(server['name'])}(\s|-->)", readme)
