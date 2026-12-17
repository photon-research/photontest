"""Atomic file I/O utilities.

All writes go to a temp file first, then atomically rename to target.
This prevents partial writes from corrupting data.
"""
import json
import tempfile
import os
from pathlib import Path
from typing import Any, Union
import pandas as pd


def atomic_write_json(path: Union[str, Path], data: Any, indent: int = 2) -> None:
    """Atomically write JSON data to a file.
    
    Args:
        path: Target file path
        data: JSON-serializable data
        indent: JSON indentation (default 2)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write to temp file in same directory (for same-filesystem rename)
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp",
        prefix=path.stem + "_",
        dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, default=str)
        # Atomic rename
        os.replace(tmp_path, path)
    except:
        # Clean up on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_parquet(path: Union[str, Path], df: pd.DataFrame, **kwargs) -> None:
    """Atomically write a DataFrame to a Parquet file.
    
    Args:
        path: Target file path
        df: DataFrame to write
        **kwargs: Additional arguments for to_parquet
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write to temp file in same directory
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp",
        prefix=path.stem + "_",
        dir=path.parent
    )
    os.close(fd)  # Close fd since pandas will open the file
    
    try:
        df.to_parquet(tmp_path, **kwargs)
        # Atomic rename
        os.replace(tmp_path, path)
    except:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_json_safe(path: Union[str, Path], default: Any = None) -> Any:
    """Load JSON file with graceful fallback on error.
    
    Args:
        path: File path to load
        default: Value to return if file doesn't exist or is invalid
        
    Returns:
        Parsed JSON data or default value
    """
    path = Path(path)
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return default








