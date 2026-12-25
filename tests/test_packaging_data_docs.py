import ast
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _project(path: str) -> dict:
    return tomllib.loads(_read(path))["project"]


def _requirement_names(requirements: list[str]) -> set[str]:
    return {
        req.split("[", 1)[0]
        .split(">", 1)[0]
        .split("<", 1)[0]
        .split("=", 1)[0]
        .split(";", 1)[0]
        .strip()
        for req in requirements
    }


def test_readme_documents_python_version_split():
    readme = " ".join(_read("README.md").split())
    root_project = _project("pyproject.toml")
    desk_project = _project("photondesk/backend/pyproject.toml")
    desk_lock = _read("photondesk/backend/uv.lock")

    assert root_project["requires-python"] == ">=3.10"
    assert desk_project["requires-python"] == root_project["requires-python"]
    assert 'requires-python = ">=3.10"' in desk_lock
    assert "PhotonTest and its Rust core run on Python 3.10 and newer" in readme
    assert _project("rust_core/pyproject.toml")["requires-python"] == ">=3.10" and "abi3-py310" in _read("rust_core/Cargo.toml")


def test_readme_documents_public_data_route_without_private_install():
    readme = _read("README.md")
    root_project = _project("pyproject.toml")

    assert "flexdata" not in root_project.get("optional-dependencies", {})
    assert "/docs/data/DATA_SOURCES.md)" in readme
    data_sources = _read("docs/data/DATA_SOURCES.md")
    assert "Use `yfinance:`" in data_sources
    assert "Use CSV paths" in data_sources


def test_readme_records_gui_packaging_decision_matching_pyproject():
    readme = _read("README.md")
    root_project = _project("pyproject.toml")
    setup_tree = ast.parse(_read("setup.py"))
    find_calls = [
        node
        for node in ast.walk(setup_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "find_packages"
    ]
    includes = []
    excludes = []
    for call in find_calls:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        includes.extend(ast.literal_eval(keywords["include"]))
        if "exclude" in keywords:
            excludes.extend(ast.literal_eval(keywords["exclude"]))

    extras = root_project["optional-dependencies"]
    assert "photontest_gui*" not in includes, (
        "the legacy NiceGUI package was removed 2026-07-30 and must not return to packaging"
    )
    assert "photondesk*" in includes
    assert "nicegui>=2.0.0" not in extras["gui"]
    assert "legacy_gui" not in extras, "the legacy_gui extra was removed 2026-07-30"
    assert "/photondesk/README.md)" in readme
    assert "legacy_gui" not in readme, (
        "README must not advertise the removed legacy_gui extra"
    )
    assert "PhotonDesk desktop app" in readme


def test_feasible_heavy_dependencies_are_extra_scoped():
    project = _project("pyproject.toml")
    base = _requirement_names(project["dependencies"])
    extras = project["optional-dependencies"]

    feasible_optional = {"yfinance", "matplotlib", "seaborn", "plotly", "pyarrow"}
    assert base.isdisjoint(feasible_optional)

    assert feasible_optional <= (
        _requirement_names(extras["plot"])
        | _requirement_names(extras["data"])
        | _requirement_names(extras["parquet"])
        | _requirement_names(extras["yfinance"])
    )
    assert "photontest[data,plot]" in extras["dev"]


def test_tier4_indicator_backend_stays_within_characterized_minor_line():
    project = _project("pyproject.toml")

    assert "pandas-ta-classic>=0.6.20,<0.7" in project["dependencies"]


def test_readme_installs_from_pypi_and_setup_installs_extras_from_source():
    readme = _read("README.md")
    setup = _read("SETUP.md")

    assert 'pip install "photontest[data]" photon-rust-core' in readme
    assert 'pip install -e ".[dev,data,research]"' in setup
    assert 'pip install -e ".[plot,plot_images]"' in setup
    assert "pip install ./rust_core" in setup
