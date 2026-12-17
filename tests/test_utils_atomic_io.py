"""Tests for photontest.utils.atomic_io module."""
import json
import pytest
import pandas as pd
from pathlib import Path


class TestAtomicWriteJson:
    """Tests for atomic_write_json function."""
    
    def test_writes_valid_json(self, tmp_path):
        """Should write valid JSON that can be read back."""
        from photontest.utils.atomic_io import atomic_write_json
        
        path = tmp_path / "test.json"
        data = {"key": "value", "number": 42, "nested": {"a": 1}}
        
        atomic_write_json(path, data)
        
        with open(path) as f:
            loaded = json.load(f)
        assert loaded == data
    
    def test_creates_parent_dirs(self, tmp_path):
        """Should create parent directories if they don't exist."""
        from photontest.utils.atomic_io import atomic_write_json
        
        path = tmp_path / "a" / "b" / "c" / "test.json"
        atomic_write_json(path, {"x": 1})
        
        assert path.exists()
        assert path.parent.exists()
    
    def test_atomic_no_partial_writes(self, tmp_path):
        """On failure, target file should not exist or be unchanged."""
        from photontest.utils.atomic_io import atomic_write_json
        
        path = tmp_path / "test.json"
        original = {"original": True}
        atomic_write_json(path, original)
        
        # Try to write something with circular reference (will fail)
        circular = {}
        circular["self"] = circular
        
        with pytest.raises(ValueError):  # json.dump raises ValueError for circular refs
            atomic_write_json(path, circular)
        
        # Original should be unchanged
        with open(path) as f:
            assert json.load(f) == original
    
    def test_handles_datetime_via_default_str(self, tmp_path):
        """Should serialize datetime objects to strings."""
        from photontest.utils.atomic_io import atomic_write_json
        from datetime import datetime
        
        path = tmp_path / "test.json"
        now = datetime.now()
        atomic_write_json(path, {"time": now})
        
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["time"] == str(now)


class TestAtomicWriteParquet:
    """Tests for atomic_write_parquet function."""
    
    def test_writes_valid_parquet(self, tmp_path):
        """Should write valid Parquet that can be read back."""
        from photontest.utils.atomic_io import atomic_write_parquet
        
        path = tmp_path / "test.parquet"
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        
        atomic_write_parquet(path, df)
        
        loaded = pd.read_parquet(path)
        pd.testing.assert_frame_equal(loaded, df)
    
    def test_creates_parent_dirs(self, tmp_path):
        """Should create parent directories if they don't exist."""
        from photontest.utils.atomic_io import atomic_write_parquet
        
        path = tmp_path / "nested" / "dir" / "test.parquet"
        df = pd.DataFrame({"x": [1]})
        
        atomic_write_parquet(path, df)
        assert path.exists()
    
    def test_preserves_multiindex(self, tmp_path):
        """Should preserve MultiIndex correctly."""
        from photontest.utils.atomic_io import atomic_write_parquet
        
        path = tmp_path / "test.parquet"
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "BTCUSDT"),
            ("2024-01-01", "ETHUSDT"),
            ("2024-01-02", "BTCUSDT"),
        ], names=["date", "symbol"])
        df = pd.DataFrame({"O": [100, 50, 101], "C": [101, 51, 102]}, index=idx)
        
        atomic_write_parquet(path, df)
        
        loaded = pd.read_parquet(path)
        pd.testing.assert_frame_equal(loaded, df)


class TestLoadJsonSafe:
    """Tests for load_json_safe function."""
    
    def test_loads_valid_json(self, tmp_path):
        """Should load valid JSON files."""
        from photontest.utils.atomic_io import load_json_safe
        
        path = tmp_path / "test.json"
        data = {"key": "value"}
        with open(path, "w") as f:
            json.dump(data, f)
        
        assert load_json_safe(path) == data
    
    def test_returns_default_on_missing(self, tmp_path):
        """Should return default for missing files."""
        from photontest.utils.atomic_io import load_json_safe
        
        path = tmp_path / "nonexistent.json"
        assert load_json_safe(path) is None
        assert load_json_safe(path, default={}) == {}
    
    def test_returns_default_on_invalid(self, tmp_path):
        """Should return default for invalid JSON."""
        from photontest.utils.atomic_io import load_json_safe
        
        path = tmp_path / "bad.json"
        path.write_text("not valid json {{{")
        
        assert load_json_safe(path, default={"fallback": True}) == {"fallback": True}

