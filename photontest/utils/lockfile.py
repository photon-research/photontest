"""Advisory file locking for coordinating cache updates.

The lock is an ``fcntl.flock`` on ``<path>.lock``. The kernel releases it when
the holder's file descriptor closes, including when the holder dies, so a lock
is never judged stale by age and never taken from a live holder. The lock file
itself stays on disk; deleting it would let two processes lock different files.
"""
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Union


class LockTimeout(Exception):
    """Raised when unable to acquire lock within timeout."""
    pass


def _lock_path(path: Union[str, Path]) -> Path:
    path = Path(path)
    return path.parent / (path.name + ".lock")


@contextmanager
def file_lock(
    path: Union[str, Path],
    timeout: float = 30.0,
    poll_interval: float = 0.1,
):
    """Hold an exclusive lock on ``path`` for the duration of the block.

    Args:
        path: Path to the resource being locked (lock file will be path.lock)
        timeout: Max seconds to wait for lock (default 30)
        poll_interval: Seconds between lock attempts (default 0.1)

    Raises:
        LockTimeout: If unable to acquire lock within timeout

    Example:
        with file_lock("/path/to/cache/manifest.json"):
            # exclusive access to update manifest
            ...
    """
    import fcntl

    lock_path = _lock_path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockTimeout(f"Could not acquire lock on {path} within {timeout}s")
                time.sleep(poll_interval)
        # Record the holder's PID for debugging.
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield
    finally:
        os.close(fd)  # releases the lock


def is_locked(path: Union[str, Path]) -> bool:
    """Return True if another holder currently has the lock on ``path``."""
    import fcntl

    lock_path = _lock_path(path)
    try:
        fd = os.open(str(lock_path), os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False
