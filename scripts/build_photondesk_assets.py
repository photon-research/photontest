"""Build deterministic PhotonDesk frontend assets and their integrity manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "photondesk" / "frontend"
BACKEND_ROOT = ROOT / "photondesk" / "backend"
STATIC = BACKEND_ROOT / "photondesk" / "static"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-install", action="store_true", help="reuse the existing node_modules"
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="generate the integrity manifest from an already-built static bundle",
    )
    args = parser.parse_args(argv)
    if not args.manifest_only:
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if npm is None:
            parser.error("Node.js/npm is required to build PhotonDesk assets")
        if not args.skip_install:
            subprocess.run([npm, "ci"], cwd=FRONTEND, check=True)
        subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)
    elif not (STATIC / "index.html").is_file():
        parser.error("--manifest-only requires an existing built static bundle")

    sys.path.insert(0, str(BACKEND_ROOT))
    from photondesk.assets import MANIFEST_NAME, build_manifest

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    manifest = build_manifest(STATIC, product_version=project["project"]["version"])
    (STATIC / MANIFEST_NAME).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(manifest['files'])} assets to {STATIC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
