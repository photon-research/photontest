"""Cross-platform data directory utilities.

Provides deterministic cache/data directory paths that work across Windows/Linux/macOS.
"""
import os
from pathlib import Path
from functools import lru_cache

try:
    import platformdirs
    _HAS_PLATFORMDIRS = True
except ImportError:
    _HAS_PLATFORMDIRS = False


@lru_cache(maxsize=1)
def get_data_dir() -> Path:
    """Get the photontest data directory.
    
    Priority:
    1. PHOTONTEST_DATA_DIR environment variable (absolute path)
    2. platformdirs.user_data_dir if available
    3. Platform-specific fallback:
       - Windows: %LOCALAPPDATA%/photontest
       - Linux: $XDG_DATA_HOME/photontest or ~/.local/share/photontest
       - macOS: ~/Library/Application Support/photontest
    
    Returns:
        Path to the data directory (created if it doesn't exist)
    """
    # Check env override first
    env_dir = os.environ.get("PHOTONTEST_DATA_DIR")
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    # Try platformdirs
    if _HAS_PLATFORMDIRS:
        path = Path(platformdirs.user_data_dir(appname="photontest", appauthor=False))
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    # Fallback based on platform
    return _fallback_data_dir()


def _fallback_data_dir() -> Path:
    """Platform-specific fallback when platformdirs is unavailable."""
    import sys
    
    if sys.platform == "win32":
        # Windows: use LOCALAPPDATA
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            path = Path(local_app) / "photontest"
        else:
            path = Path.home() / "AppData" / "Local" / "photontest"
    elif sys.platform == "darwin":
        # macOS: use Application Support
        path = Path.home() / "Library" / "Application Support" / "photontest"
    else:
        # Linux/Unix: use XDG_DATA_HOME or ~/.local/share
        xdg_data = os.environ.get("XDG_DATA_HOME")
        if xdg_data:
            path = Path(xdg_data) / "photontest"
        else:
            path = Path.home() / ".local" / "share" / "photontest"
    
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir(subdir: str = "") -> Path:
    """Get a cache subdirectory under the data dir.
    
    Args:
        subdir: Optional subdirectory path (e.g., "binance_vision/um/1d")
        
    Returns:
        Path to the cache subdirectory (created if it doesn't exist)
    """
    base = get_data_dir()
    if subdir:
        sub = Path(subdir)
        # Avoid directory traversal / escaping the data dir.
        if sub.is_absolute() or sub.drive or sub.root or ".." in sub.parts:
            raise ValueError(f"Cache subdir must be a relative safe path, got: {subdir!r}")
        path = base / sub
    else:
        path = base
    path.mkdir(parents=True, exist_ok=True)
    return path


def clear_data_dir_cache():
    """Clear the cached data directory path (for testing)."""
    get_data_dir.cache_clear()







