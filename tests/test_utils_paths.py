"""Tests for photontest.utils.paths module."""
import os
import sys
import pytest
from pathlib import Path


class TestGetDataDir:
    """Tests for get_data_dir function."""
    
    def test_env_override_takes_priority(self, tmp_path, monkeypatch):
        """PHOTONTEST_DATA_DIR env var should override all other methods."""
        from photontest.utils.paths import get_data_dir, clear_data_dir_cache
        
        clear_data_dir_cache()
        custom_dir = tmp_path / "custom_data"
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(custom_dir))
        
        result = get_data_dir()
        assert result == custom_dir
        assert result.exists()
        
        clear_data_dir_cache()
    
    def test_creates_directory_if_missing(self, tmp_path, monkeypatch):
        """Data directory should be created if it doesn't exist."""
        from photontest.utils.paths import get_data_dir, clear_data_dir_cache
        
        clear_data_dir_cache()
        new_dir = tmp_path / "new" / "nested" / "dir"
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(new_dir))
        
        assert not new_dir.exists()
        result = get_data_dir()
        assert result.exists()
        
        clear_data_dir_cache()
    
    def test_result_is_cached(self, tmp_path, monkeypatch):
        """Repeated calls should return cached result."""
        from photontest.utils.paths import get_data_dir, clear_data_dir_cache
        
        clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        
        result1 = get_data_dir()
        result2 = get_data_dir()
        assert result1 is result2
        
        clear_data_dir_cache()
    
    def test_fallback_linux(self, tmp_path, monkeypatch):
        """On Linux without platformdirs, should use XDG or ~/.local/share."""
        from photontest.utils import paths
        from photontest.utils.paths import _fallback_data_dir
        
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        
        # Mock home
        mock_home = tmp_path / "home"
        mock_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: mock_home)
        
        result = _fallback_data_dir()
        assert "photontest" in str(result)
        assert result.exists()
    
    def test_fallback_windows(self, tmp_path, monkeypatch):
        """On Windows, should use LOCALAPPDATA."""
        from photontest.utils.paths import _fallback_data_dir
        
        monkeypatch.setattr(sys, "platform", "win32")
        local_app = tmp_path / "AppData" / "Local"
        local_app.mkdir(parents=True)
        monkeypatch.setenv("LOCALAPPDATA", str(local_app))
        
        result = _fallback_data_dir()
        assert result == local_app / "photontest"
        assert result.exists()
    
    def test_fallback_macos(self, tmp_path, monkeypatch):
        """On macOS, should use ~/Library/Application Support."""
        from photontest.utils.paths import _fallback_data_dir
        
        monkeypatch.setattr(sys, "platform", "darwin")
        mock_home = tmp_path / "home"
        mock_home.mkdir()
        monkeypatch.setattr(Path, "home", lambda: mock_home)
        
        result = _fallback_data_dir()
        assert "Library" in str(result) and "Application Support" in str(result)
        assert result.exists()


class TestGetCacheDir:
    """Tests for get_cache_dir function."""
    
    def test_creates_subdirectory(self, tmp_path, monkeypatch):
        """Should create nested subdirectories."""
        from photontest.utils.paths import get_cache_dir, clear_data_dir_cache
        
        clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        
        result = get_cache_dir("binance_vision/um/1d")
        assert result == tmp_path / "binance_vision" / "um" / "1d"
        assert result.exists()
        
        clear_data_dir_cache()
    
    def test_empty_subdir_returns_base(self, tmp_path, monkeypatch):
        """Empty subdir should return base data dir."""
        from photontest.utils.paths import get_cache_dir, get_data_dir, clear_data_dir_cache
        
        clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

        result = get_cache_dir("")
        assert result == get_data_dir()
        
        clear_data_dir_cache()

    def test_rejects_absolute_or_traversal_subdir(self, tmp_path, monkeypatch):
        from photontest.utils.paths import get_cache_dir, clear_data_dir_cache

        clear_data_dir_cache()
        monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))
        with pytest.raises(ValueError, match="relative safe path"):
            get_cache_dir("../escape")
        with pytest.raises(ValueError, match="relative safe path"):
            get_cache_dir("/tmp/escape")
        clear_data_dir_cache()








