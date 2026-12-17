"""Tests for DataCatalog service."""
import pytest
import tempfile
from pathlib import Path
import pandas as pd
from photontest.app_services.services.data_catalog import DataCatalog, DataFileInfo, get_catalog

class TestDataFileInfo:
    def test_size_mb(self):
        info = DataFileInfo(
            path="/test.csv",
            name="test.csv",
            format="csv",
            size_bytes=1024 * 1024 * 5,  # 5 MB
            modified_at=None,
        )
        assert info.size_mb == 5.0
    
    def test_to_dict(self):
        info = DataFileInfo(
            path="/test.csv",
            name="test.csv",
            format="csv",
            size_bytes=1024 * 1024,
            modified_at=None,
            row_count=100,
            columns=["a", "b"],
        )
        d = info.to_dict()
        assert d["name"] == "test.csv"
        assert d["rows"] == 100
        assert d["columns"] == ["a", "b"]

class TestDataCatalog:
    def test_browsing_one_file_does_not_stale_the_next_catalog_scan(self, tmp_path):
        path = tmp_path / "daily.csv"
        path.write_text("x\n1\n", encoding="utf-8")
        catalog = DataCatalog([str(tmp_path)])

        first = catalog.get_file_info(path)
        path.write_text("x\n123456789\n", encoding="utf-8")

        browsed_again = catalog.get_file_info(path)
        rescanned = catalog.scan()[0]

        assert browsed_again.size_bytes == path.stat().st_size
        assert rescanned.size_bytes == path.stat().st_size
        assert rescanned.size_bytes > first.size_bytes

    def test_scan_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            catalog = DataCatalog([tmpdir])
            files = catalog.scan()
            assert files == []
    
    def test_scan_csv_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test CSV
            df = pd.DataFrame({"date": ["2024-01-01"], "symbol": ["BTC"], "close": [100.0]})
            csv_path = Path(tmpdir) / "test.csv"
            df.to_csv(csv_path, index=False)
            catalog = DataCatalog([tmpdir])
            files = catalog.scan()
            assert len(files) == 1
            assert files[0].name == "test.csv"
            assert files[0].format == "csv"

    def test_scan_excludes_ignored_directory_tree(self, tmp_path: Path):
        dataset = tmp_path / "prices.csv"
        ignored = tmp_path / "node_modules" / "pkg" / "table.csv"
        dataset.write_text("date,symbol,C\n2024-01-01,AAA,1\n", encoding="utf-8")
        ignored.parent.mkdir(parents=True)
        ignored.write_text("case,value\nx,1\n", encoding="utf-8")

        files = DataCatalog([str(tmp_path)]).scan()

        assert [file.name for file in files] == ["prices.csv"]
    
    def test_get_detailed_info(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({
                "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                "symbol": ["BTC", "ETH", "BTC"],
                "close": [100.0, 200.0, 150.0],
            })
            csv_path = Path(tmpdir) / "test.csv"
            df.to_csv(csv_path, index=False)
            catalog = DataCatalog([tmpdir])
            catalog.scan()
            info = catalog.get_detailed_info(str(csv_path))
            assert info.row_count == 3
            assert "date" in info.columns
            assert "symbol" in info.columns
            assert info.date_range == ("2024-01-01", "2024-01-03")

    def test_get_detailed_info_csv_without_trailing_newline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "no_newline.csv"
            csv_path.write_text("date,symbol,close\n2024-01-01,BTC,100\n2024-01-02,ETH,200", encoding="utf-8")
            catalog = DataCatalog([tmpdir])
            catalog.scan()
            info = catalog.get_detailed_info(str(csv_path))
            assert info.row_count == 2
    
    def test_load_data_reads_current_file_contents(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
            csv_path = Path(tmpdir) / "test.csv"
            df.to_csv(csv_path, index=False)
            catalog = DataCatalog([tmpdir])
            catalog.scan()
            first = catalog.load_data(str(csv_path))
            assert first.equals(df)

            updated = pd.DataFrame({"a": [7], "b": [8]})
            updated.to_csv(csv_path, index=False)
            second = catalog.load_data(str(csv_path))
            assert second.equals(updated)
    
    def test_preview_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({"x": range(100), "y": range(100)})
            csv_path = Path(tmpdir) / "test.csv"
            df.to_csv(csv_path, index=False)
            catalog = DataCatalog([tmpdir])
            catalog.scan()
            preview = catalog.preview_data(str(csv_path), n_rows=5)
            assert len(preview) == 5
            assert list(preview.columns) == ["x", "y"]

    def test_direct_reads_refuse_traversal_and_symlink_escape(self, tmp_path):
        allowed = tmp_path / "allowed"
        outside = tmp_path / "outside"
        allowed.mkdir()
        outside.mkdir()
        secret = outside / "secret.csv"
        secret.write_text("x\n1\n", encoding="utf-8")
        (allowed / "escape.csv").symlink_to(secret)
        catalog = DataCatalog([str(allowed)])

        with pytest.raises(ValueError, match="configured roots"):
            catalog.get_detailed_info(str(allowed / ".." / "outside" / "secret.csv"))
        with pytest.raises(ValueError, match="configured roots"):
            catalog.preview_data(str(allowed / "escape.csv"))
    
    def test_list_directories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            catalog = DataCatalog([tmpdir])
            dirs = catalog.list_directories()
            assert len(dirs) == 1
            assert dirs[0] == str(Path(tmpdir).resolve())
    
    def test_add_and_remove_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir1:
            with tempfile.TemporaryDirectory() as tmpdir2:
                catalog = DataCatalog([tmpdir1])
                assert len(catalog.list_directories()) == 1
                # Add second directory
                catalog.add_directory(tmpdir2)
                assert len(catalog.list_directories()) == 2
                # Remove second directory
                result = catalog.remove_directory(tmpdir2)
                assert result is True
                assert len(catalog.list_directories()) == 1
                # Remove again should return False
                result = catalog.remove_directory(tmpdir2)
                assert result is False
    
    def test_remove_directory_clears_metadata_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({"a": [1, 2, 3]})
            csv_path = Path(tmpdir) / "test.csv"
            df.to_csv(csv_path, index=False)
            catalog = DataCatalog([tmpdir])
            catalog.scan()
            assert catalog.get_file_info(csv_path) is not None
            assert len(catalog.scan()) == 1
            # Removing the directory clears its cached metadata and configured root.
            catalog.remove_directory(tmpdir)
            assert catalog.scan(force=True) == []

def test_get_catalog_singleton():
    c1 = get_catalog()
    c2 = get_catalog()
    assert c1 is c2
