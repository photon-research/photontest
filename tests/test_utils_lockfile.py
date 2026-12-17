"""Tests for photontest.utils.lockfile module."""
import os
import pytest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


class TestFileLock:
    """Tests for file_lock context manager."""
    
    def test_creates_lock_and_releases_it(self, tmp_path):
        """The lock file is created; the lock is released on exit (the file stays)."""
        from photontest.utils.lockfile import file_lock, is_locked
        
        target = tmp_path / "resource.json"
        lock_path = tmp_path / "resource.json.lock"
        
        assert not lock_path.exists()
        
        with file_lock(target):
            assert lock_path.exists()
            assert is_locked(target)
        
        assert not is_locked(target)
    
    def test_lock_contains_pid(self, tmp_path):
        """Lock file should contain the process PID."""
        from photontest.utils.lockfile import file_lock
        
        target = tmp_path / "resource.json"
        lock_path = tmp_path / "resource.json.lock"
        
        with file_lock(target):
            content = lock_path.read_text()
            assert str(os.getpid()) in content
    
    def test_lock_prevents_concurrent_access(self, tmp_path):
        """Second lock attempt should wait."""
        from photontest.utils.lockfile import file_lock, LockTimeout
        
        target = tmp_path / "resource.json"
        
        with file_lock(target):
            # Try to acquire same lock with short timeout
            with pytest.raises(LockTimeout):
                with file_lock(target, timeout=0.2):
                    pass
    
    def test_leftover_lock_file_without_holder_is_free(self, tmp_path):
        """A lock file left by a dead holder (or an older version) does not block."""
        from photontest.utils.lockfile import file_lock
        
        target = tmp_path / "resource.json"
        lock_path = tmp_path / "resource.json.lock"
        
        lock_path.write_text("12345\n")
        
        with file_lock(target, timeout=0.2):
            assert str(os.getpid()) in lock_path.read_text()
    
    def test_lock_cleans_up_on_exception(self, tmp_path):
        """Lock should be released even if exception occurs."""
        from photontest.utils.lockfile import file_lock
        
        target = tmp_path / "resource.json"
        lock_path = tmp_path / "resource.json.lock"
        
        with pytest.raises(ValueError):
            with file_lock(target):
                assert lock_path.exists()
                raise ValueError("Test error")
        
        with file_lock(target, timeout=0.2):
            pass
    
    def test_sequential_locks_work(self, tmp_path):
        """Multiple sequential lock/unlock cycles should work."""
        from photontest.utils.lockfile import file_lock
        
        target = tmp_path / "resource.json"
        
        for i in range(5):
            with file_lock(target):
                pass


class TestIsLocked:
    """Tests for is_locked function."""
    
    def test_returns_false_no_lock(self, tmp_path):
        """Should return False when no lock exists."""
        from photontest.utils.lockfile import is_locked
        
        target = tmp_path / "resource.json"
        assert not is_locked(target)
    
    def test_returns_true_with_lock(self, tmp_path):
        """Should return True when lock exists and is fresh."""
        from photontest.utils.lockfile import file_lock, is_locked
        
        target = tmp_path / "resource.json"
        
        with file_lock(target):
            assert is_locked(target)
    
    def test_returns_false_for_unheld_lock_file(self, tmp_path):
        """A lock file nobody holds is not locked."""
        from photontest.utils.lockfile import is_locked
        
        target = tmp_path / "resource.json"
        lock_path = tmp_path / "resource.json.lock"
        
        lock_path.write_text("old\n")
        
        assert not is_locked(target)








