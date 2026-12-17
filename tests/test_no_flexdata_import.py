"""The data package is imported as ``photondata``; no code may name the old module ``flexdata``."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

# Module-name uses only. Contract names (data_source "flexdata", FLEXDATA_* env, paths) stay.
PATTERNS = [
    r"^\s*(import|from) flexdata\b",
    r"find_spec\(['\"]flexdata",
    r"import_module\(['\"]flexdata",
    r"importorskip\(['\"]flexdata",
    r"metadata\.(version|distribution)\(['\"]flexdata",
    r"_module_available\(['\"]flexdata",
    r"ModuleType\(['\"]flexdata",
    r"sys\.modules(, |\.get\(|\.pop\(|\[)['\"]flexdata['\"]",
    r"setattr\(['\"]flexdata\.",
]


def test_no_code_names_the_flexdata_module():
    args = ["git", "-C", str(ROOT), "grep", "-nE"]
    for pattern in PATTERNS:
        args += ["-e", pattern]
    args += ["--", "*.py", "*.sh", ":!tests/test_no_flexdata_import.py", ":!docs/plans/**/evidence/**"]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode in (0, 1), result.stderr
    assert result.stdout == ""
