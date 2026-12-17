import threading
from datetime import date

import pandas as pd


def test_binancevision_sync_can_be_cancelled(tmp_path, monkeypatch):
    from photontest.utils.paths import clear_data_dir_cache
    clear_data_dir_cache()
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path))

    from photontest.data_sources.binance_vision import BinanceVisionProvider
    import photontest.data_sources.binance_vision as bv

    provider = BinanceVisionProvider(market="um")

    # Make list_symbols deterministic without network
    provider.list_symbols = lambda **kw: ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

    # Fake download that returns a tiny df quickly
    def fake_download(url: str, timeout: float = 30.0):
        df = pd.DataFrame(
            {"O": [1.0], "H": [1.0], "L": [1.0], "C": [1.0], "V": [1.0], "QV": [1.0]},
            index=[date(2024, 1, 1)],
        )
        return (df, 10)

    monkeypatch.setattr(bv, "download_and_parse_with_size", fake_download)

    cancel = threading.Event()

    # Cancel after first progress callback
    seen = {"n": 0}
    messages = []

    def progress_cb(msg, cur, total):
        messages.append(msg)
        seen["n"] += 1
        if seen["n"] >= 1:
            cancel.set()

    report = provider.ensure_synced(
        start_date="2024-01-01",
        end_date="2024-01-10",
        symbols=None,
        progress_callback=progress_cb,
        should_cancel=cancel.is_set,
    )

    assert "cancel" in " ".join(report.warnings).lower()
    assert report.status == "cancelled"
    assert not report.success
    assert "Sync complete" not in messages
    clear_data_dir_cache()








