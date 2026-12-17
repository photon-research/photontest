#!/usr/bin/env python3
"""Build the backtest beta release files from the committed tree. Nothing is uploaded.

Needs rustup and a clean checkout. Run from the repository root:

    uv run --no-project --python 3.12 --with maturin==1.16.0 --with ziglang==0.17.1 --with build==1.5.0 \
        python tools/build_release_files.py --out /path/to/empty/folder

Output: the PhotonTest wheel, prebuilt Rust core wheels for Linux (supported) and Windows (experimental),
INSTALL.md, AGENTS.md, RELEASE.txt and SHA256SUMS.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WINDOWS_TARGET = "x86_64-pc-windows-gnu"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True, capture_output=True).stdout.strip()


def build(out: Path) -> None:
    if _git("status", "--porcelain"):
        raise SystemExit("the checkout has uncommitted changes: release files must come from a commit")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rustup", "target", "add", WINDOWS_TARGET], check=True)
    env = dict(os.environ)
    env.setdefault("CARGO_BUILD_JOBS", "4")
    maturin = ["maturin", "build", "--release", "--strip", "--zig", "-i", "python3.12", "-o", str(out)]

    with tempfile.TemporaryDirectory(prefix="photontest-release-") as temp:
        source = Path(temp) / "source"
        source.mkdir()
        archive = Path(temp) / "source.tar"
        _git("archive", "--format=tar", "-o", str(archive), "HEAD")
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        archive.unlink()
        env["CARGO_TARGET_DIR"] = str(Path(temp) / "target")
        subprocess.run([*maturin, "--compatibility", "manylinux2014"], cwd=source / "rust_core", env=env, check=True)
        # The import-library feature lets a Linux host link a Windows extension without a Windows Python.
        subprocess.run([*maturin, "--target", WINDOWS_TARGET, "--features", "pyo3/generate-import-lib"],
                       cwd=source / "rust_core", env=env, check=True)
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(source)], env=env,
                       check=True)

    shutil.copyfile(ROOT / "docs" / "guides" / "BETA_INSTALL.md", out / "INSTALL.md")
    shutil.copyfile(ROOT / "AGENTS.md", out / "AGENTS.md")
    (out / "RELEASE.txt").write_text(
        f"PhotonTest backtest beta\ncommit {_git('rev-parse', 'HEAD')}\n"
        "supported: Linux x86-64, Python 3.12\n"
        "experimental, not supported: Windows x86-64 (checked only under Wine, not on real Windows)\n"
        "not included: live and paper trading\n", encoding="utf-8")
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in sorted(out.iterdir())
            if path.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print("\n".join(sums))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out.resolve())
