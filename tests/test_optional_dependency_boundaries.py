import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_base_import_does_not_require_optional_data_or_plotting_dependencies():
    code = r"""
import importlib.abc
import sys

blocked = {"yfinance", "matplotlib", "seaborn", "plotly", "pyarrow"}


class OptionalDependencyBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError(f"blocked optional dependency: {fullname}")
        return None


sys.meta_path.insert(0, OptionalDependencyBlocker())

import photontest

assert photontest.load_csv
assert photontest.calculate_stats
assert photontest.create_equity_chart
for name in blocked:
    assert name not in sys.modules, f"{name} was imported eagerly"
print("optional-import-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "optional-import-ok" in completed.stdout
