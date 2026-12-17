"""Explicit, local-only PhotonDesk support bundle download."""

from __future__ import annotations

from pathlib import Path
import tempfile

from fastapi import APIRouter
from fastapi.responses import Response

from photontest import __version__
from photontest.support_bundle import create_support_bundle


router = APIRouter(prefix="/api/support", tags=["support"])


def _source_root() -> Path | None:
    """Return the source checkout when running from one; installed wheels have none."""
    candidate = Path(__file__).resolve().parents[4]
    return candidate if (candidate / ".git").exists() else None


@router.post("/bundle")
def support_bundle() -> Response:
    """Generate one bounded ZIP in a temporary directory and return it to the user."""
    filename = f"photontest-support-{__version__}.zip"
    with tempfile.TemporaryDirectory(prefix="photontest-support-") as directory:
        path = Path(directory) / filename
        create_support_bundle(
            path,
            repo_root=_source_root(),
            capability_state={
                "surface": "photondesk",
                "native_realtest_evidence": "not_collected",
                "live_authority": "not_granted_by_support_bundle",
            },
        )
        payload = path.read_bytes()
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
