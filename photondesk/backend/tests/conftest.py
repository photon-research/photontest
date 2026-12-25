"""Keep backend test defaults inside one writable process-local directory."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


_TEST_ROOT = Path(tempfile.gettempdir()) / f"photondesk-pytest-{os.getpid()}"
# B19: forced, not setdefault: an inherited PHOTONDESK_DATA_DIR/DB_PATH must
# never point tests at the owner's real database.
os.environ["PHOTONDESK_DATA_DIR"] = str(_TEST_ROOT / "photondesk")
os.environ.pop("PHOTONDESK_DB_PATH", None)
# The startup engine warm-up runs real backtests; tests that start the app skip it.
# New scripts, the first-run script and opened RTS examples never land in the owner's ~/PhotonTest.
os.environ["PHOTONDESK_SCRIPTS_DIR"] = str(_TEST_ROOT / "scripts")
os.environ.setdefault(
    "PHOTONTEST_TRIAL_REGISTRY_PATH", str(_TEST_ROOT / "trial_registry.sqlite3")
)
os.environ.setdefault("PHOTONTEST_GUI_DATA_DIR", str(_TEST_ROOT / "photontest_gui"))
os.environ.setdefault("PHOTONTEST_LIVE_DATA_DIR", str(_TEST_ROOT / "live_data"))

import photontest.data as _photontest_data  # noqa: E402  (after the folders above)
import photontest.local_security as _local_security  # noqa: E402

# Prices a test downloads or makes up are never saved in the owner's ~/PhotonTest.
_photontest_data.yahoo_folder = lambda: _TEST_ROOT / "yahoo"
# Never the keys and the token of this computer's owner (photontest-live setup).
_local_security.live_settings_path = lambda: _TEST_ROOT / "live.env"
