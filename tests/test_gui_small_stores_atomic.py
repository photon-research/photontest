import tempfile
from pathlib import Path

from photontest.app_services.services.import_store import ImportStore
from photontest.app_services.services.trade_import import ImportedTradeList


def test_import_store_roundtrip_atomic():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ImportStore(storage_dir=Path(tmpdir))
        imported = ImportedTradeList(
            id="import_123",
            name="x",
            source_path="/tmp/x.csv",
            format_detected="generic",
            initial_capital=100000.0,
            trades=[],
            equity_dates=[],
            equity_curve=[],
            drawdowns=[],
            metrics={},
            strategies=[],
            symbols=[],
            trade_count=0,
            date_range=("", ""),
        )
        store.save(imported)
        loaded = store.load("import_123")
        assert loaded is not None
        assert loaded.id == "import_123"







