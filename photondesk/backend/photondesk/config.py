"""PhotonDesk backend configuration."""

import os
from pathlib import Path


def _expand_path(path_str: str) -> Path:
    return Path(path_str).expanduser()


DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "photondesk"
DATA_DIR = _expand_path(os.environ.get("PHOTONDESK_DATA_DIR", str(DEFAULT_DATA_DIR)))
DB_PATH = _expand_path(
    os.environ.get("PHOTONDESK_DB_PATH", str(DATA_DIR / "photondesk.db"))
)
# Not in the hidden data folder: Ubuntu's own Firefox may not read a page there.
START_PAGE = (DATA_DIR if "PHOTONDESK_DATA_DIR" in os.environ else Path.home() / "PhotonTest") / "start.html"
HOST = "127.0.0.1"
PORT = 3200

# Conservative single-user bounds. They are configurable for expert workloads,
# but never silently truncate economic results.
MAX_CONCURRENT_RUNS = max(1, int(os.environ.get("PHOTONDESK_MAX_CONCURRENT_RUNS", "2")))
MAX_RUN_SECONDS = max(1, int(os.environ.get("PHOTONDESK_MAX_RUN_SECONDS", "3600")))
MAX_RESULT_BYTES = max(
    1, int(os.environ.get("PHOTONDESK_MAX_RESULT_BYTES", str(100 * 1024 * 1024)))
)
MAX_DATABASE_BYTES = max(
    1, int(os.environ.get("PHOTONDESK_MAX_DATABASE_BYTES", str(2 * 1024**3)))
)
MAX_RETAINED_RUNS = max(1, int(os.environ.get("PHOTONDESK_MAX_RETAINED_RUNS", "1000")))
