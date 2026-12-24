"""Test data catalog API endpoints."""

import sys
import tempfile
import os
import types
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from photondesk.db import init_db, get_connection
from photondesk.services.session_store import SessionStore

# Ensure canonical app-services imports resolve from the source tree when
# photontest is not installed editable in the backend environment.
_PHOTONTEST_ROOT = str(Path(__file__).parents[3])  # .../photontest/photondesk/backend/tests -> .../photontest
if _PHOTONTEST_ROOT not in sys.path:
    sys.path.insert(0, _PHOTONTEST_ROOT)


@pytest.fixture
def data_dir(tmp_path):
    """Create a temp dir with sample CSV files."""
    csv1 = tmp_path / "spy_daily.csv"
    csv1.write_text("date,open,high,low,close,volume\n2024-01-02,470.0,472.0,469.0,471.0,100000\n2024-06-28,540.0,542.0,539.0,541.0,120000\n")
    csv2 = tmp_path / "qqq_daily.csv"
    csv2.write_text("date,open,high,low,close,volume\n2024-01-02,390.0,392.0,389.0,391.0,80000\n")
    return tmp_path


@pytest.fixture
async def client(data_dir):
    import photondesk.main as main_module

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        # Set data catalog directories via environment
        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)

        # Force a fresh catalog that uses the temp data_dir
        import photondesk.routes.data as data_route_module
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

        conn.close()
        main_module._session_store = None
        # Reset module-level catalog so other tests don't get a stale one
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)


@pytest.mark.asyncio
async def test_list_datasets(client):
    resp = await client.get("/api/data/catalog")
    assert resp.status_code == 200
    files = resp.json()["files"]
    assert len(files) >= 2
    names = [f["name"] for f in files]
    assert "spy_daily.csv" in names
    assert "qqq_daily.csv" in names


@pytest.mark.asyncio
async def test_dataset_has_metadata(client):
    resp = await client.get("/api/data/catalog")
    files = resp.json()["files"]
    spy = next(f for f in files if f["name"] == "spy_daily.csv")
    assert "path" in spy
    assert "size_mb" in spy
    assert spy["format"] == "csv"


@pytest.mark.asyncio
async def test_preview_dataset(client):
    resp = await client.get("/api/data/catalog")
    files = resp.json()["files"]
    spy = next(f for f in files if f["name"] == "spy_daily.csv")
    resp2 = await client.get(f"/api/data/preview?path={spy['path']}")
    assert resp2.status_code == 200
    body = resp2.json()
    assert "columns" in body
    assert "rows" in body
    assert len(body["rows"]) > 0


@pytest.mark.asyncio
async def test_preview_missing_file(client, data_dir):
    # Missing file INSIDE the allowed dir -> 404: it passes the allowlist (403)
    # check, then fails the existence (404) check. The allowlist runs first now
    # (FF4) so an out-of-tree path returns 403 (see the dedicated test below);
    # an in-allowlist missing path still surfaces as 404.
    resp = await client.get(f"/api/data/preview?path={data_dir / 'nonexistent.csv'}")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_providers(client):
    """Providers endpoint returns the documented default providers with flags."""
    resp = await client.get("/api/data/providers")
    assert resp.status_code == 200
    providers = resp.json()
    ids = {p["id"] for p in providers}
    # Documented defaults (DATA_SOURCES.md) plus the local-file provider.
    assert {"local", "flexdata", "yfinance", "binancevision"}.issubset(ids)

    local = next(p for p in providers if p["id"] == "local")
    assert local["browsable"] is True
    assert local["available"] is True

    flexdata = next(p for p in providers if p["id"] == "flexdata")
    # flexdata is a valid engine data source but not enumerable as files.
    assert flexdata["browsable"] is False
    assert flexdata["data_source_prefix"] == "flexdata:"
    # Honest availability flag (flexdata is not installed in this env).
    assert isinstance(flexdata["available"], bool)


@pytest.mark.asyncio
async def test_catalog_local_provider_lists_files(client):
    """The local provider param returns the scanned file listing."""
    resp = await client.get("/api/data/catalog?provider=local")
    assert resp.status_code == 200
    files = resp.json()["files"]
    names = [f["name"] for f in files]
    assert "spy_daily.csv" in names


@pytest.mark.asyncio
async def test_catalog_refresh_rescans_for_new_files(client, data_dir):
    """`refresh=true` forces a fresh disk scan so newly-added files appear.

    Without refresh the catalog serves its cached scan (X19: the explorer/picker
    'Rescan' action must pick up files added after the initial scan).
    """
    # Baseline cached scan does not include a file added after the catalog built.
    await client.get("/api/data/catalog?recursive=true")
    new_file = data_dir / "iwm_daily.csv"
    new_file.write_text("date,open,high,low,close,volume\n2024-01-02,200.0,201.0,199.0,200.5,50000\n")

    cached = await client.get("/api/data/catalog?recursive=true")
    assert cached.status_code == 200
    assert "iwm_daily.csv" not in [f["name"] for f in cached.json()["files"]]

    refreshed = await client.get("/api/data/catalog?recursive=true&refresh=true")
    assert refreshed.status_code == 200
    assert "iwm_daily.csv" in [f["name"] for f in refreshed.json()["files"]]

    # Browsing one directory always reads the disk, so no rescan is needed.
    browsed = await client.get("/api/data/catalog")
    assert "iwm_daily.csv" in [f["name"] for f in browsed.json()["files"]]


@pytest.mark.asyncio
async def test_catalog_nonlocal_provider_degrades_gracefully(client):
    """A known non-local provider returns an empty listing, never crashes."""
    resp = await client.get("/api/data/catalog?provider=flexdata")
    assert resp.status_code == 200
    assert resp.json()["files"] == []
    assert resp.json()["total"] == 0


@pytest.mark.asyncio
async def test_catalog_unknown_provider_rejected(client):
    """An unknown/misspelled provider is rejected with a clear error."""
    resp = await client.get("/api/data/catalog?provider=bogusprovider")
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Path-traversal / arbitrary-file-read security tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_preview_inside_allowed_dir_succeeds(client, data_dir):
    """A file inside the catalog data dir can be previewed (200)."""
    path = str(data_dir / "spy_daily.csv")
    resp = await client.get(f"/api/data/preview?path={path}")
    assert resp.status_code == 200
    body = resp.json()
    assert "columns" in body
    assert len(body["rows"]) > 0


@pytest.mark.asyncio
async def test_preview_outside_allowed_dir_returns_403(data_dir):
    """A file outside all catalog data dirs is rejected with 403 (path-traversal guard)."""
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module
    import tempfile

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
        from photondesk.db import init_db, get_connection
        from photondesk.services.session_store import SessionStore

        # Create a legit-looking CSV in a completely separate temp dir (not data_dir).
        outside_file = Path(outside_tmp) / "secrets.csv"
        outside_file.write_text("secret,value\npassword,hunter2\n")

        db_path = Path(db_tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        # Catalog is restricted to data_dir only (does NOT include outside_tmp).
        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get(f"/api/data/preview?path={outside_file}")

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    assert "denied" in resp.json()["detail"].lower() or "outside" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_preview_missing_file_outside_allowed_dir_returns_403(data_dir):
    """A MISSING path outside the allowlist returns 403, not 404 (FF4).

    The allowlist (403) check now runs BEFORE the existence (404) check, so a
    crafted out-of-tree path can't be used as a file-existence oracle: existing
    and missing out-of-tree paths return the same 403.
    """
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module
    import tempfile

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
        from photondesk.db import init_db, get_connection
        from photondesk.services.session_store import SessionStore

        # A path that does NOT exist, in a dir the catalog doesn't allow.
        missing_outside = Path(outside_tmp) / "does_not_exist.csv"

        db_path = Path(db_tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get(f"/api/data/preview?path={missing_outside}")

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    assert "denied" in resp.json()["detail"].lower() or "outside" in resp.json()["detail"].lower()


@pytest.mark.asyncio
async def test_preview_rows_rejects_zero(client, data_dir):
    """preview rows is bounded (ge=1): 0 is rejected as a validation error (422)."""
    path = str(data_dir / "spy_daily.csv")
    resp = await client.get(f"/api/data/preview?path={path}&rows=0")
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_preview_rows_rejects_above_cap(client, data_dir):
    """preview rows is bounded (le=1000): an over-cap value is rejected (422)."""
    path = str(data_dir / "spy_daily.csv")
    resp = await client.get(f"/api/data/preview?path={path}&rows=1001")
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# L9: Provider symbol enumeration when the backing library is installed
# ---------------------------------------------------------------------------

def _fake_flexdata(symbols_by_market: dict[str, list[str]], crypto: list[str] | None = None):
    """Build a fake `flexdata` module mirroring the documented enumeration API
    (`fd.symbols(market=...)`, `fd.crypto_symbols()`)."""
    mod = types.ModuleType("photondata")

    def symbols(market: str | None = None):
        if market is None:
            return list(symbols_by_market.get("equities", []))
        return list(symbols_by_market.get(market, []))

    def crypto_symbols():
        return list(crypto or [])

    mod.symbols = symbols
    mod.crypto_symbols = crypto_symbols
    return mod


@pytest.mark.asyncio
async def test_providers_expose_symbol_enumerable_flag(client):
    """Each provider reports whether its symbols can be enumerated here.

    The flag is honest: it is True only when the backing library is importable
    AND exposes an enumeration API (flexdata). yfinance is a quote downloader
    with no offline symbol list, so it is never symbol_enumerable. local files
    are browsed as files, not enumerated as symbols.
    """
    resp = await client.get("/api/data/providers")
    assert resp.status_code == 200
    providers = resp.json()
    for p in providers:
        assert "symbol_enumerable" in p
        assert isinstance(p["symbol_enumerable"], bool)

    local = next(p for p in providers if p["id"] == "local")
    assert local["symbol_enumerable"] is False

    yf = next(p for p in providers if p["id"] == "yfinance")
    assert yf["symbol_enumerable"] is False


@pytest.mark.asyncio
async def test_flexdata_symbol_enumerable_when_library_installed(client, monkeypatch):
    """When flexdata is importable, the flexdata provider is symbol_enumerable."""
    monkeypatch.setitem(
        sys.modules,
        "photondata",
        _fake_flexdata({"equities": ["AAPL", "MSFT"]}),
    )
    resp = await client.get("/api/data/providers")
    assert resp.status_code == 200
    flexdata = next(p for p in resp.json() if p["id"] == "flexdata")
    assert flexdata["available"] is True
    assert flexdata["symbol_enumerable"] is True


@pytest.mark.asyncio
async def test_symbols_flexdata_enumerates_when_installed(client, monkeypatch):
    """/api/data/symbols lists flexdata symbols when the library is installed."""
    monkeypatch.setitem(
        sys.modules,
        "photondata",
        _fake_flexdata(
            {"equities": ["AAPL", "MSFT", "SPY", "QQQ"], "futures": ["ES", "NQ"]},
            crypto=["BTCUSDT", "ETHUSDT"],
        ),
    )
    resp = await client.get("/api/data/symbols?provider=flexdata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "flexdata"
    assert body["available"] is True
    assert "AAPL" in body["symbols"]
    assert "SPY" in body["symbols"]
    # markets advertised for drill-down
    assert "futures" in body["markets"]


@pytest.mark.asyncio
async def test_symbols_flexdata_market_filter(client, monkeypatch):
    """A market filter narrows enumeration (e.g. crypto perps)."""
    monkeypatch.setitem(
        sys.modules,
        "photondata",
        _fake_flexdata(
            {"equities": ["AAPL"], "futures": ["ES", "NQ"]},
            crypto=["BTCUSDT", "ETHUSDT"],
        ),
    )
    resp = await client.get("/api/data/symbols?provider=flexdata&market=crypto")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["symbols"]) == {"BTCUSDT", "ETHUSDT"}

    fut = await client.get("/api/data/symbols?provider=flexdata&market=futures")
    assert set(fut.json()["symbols"]) == {"ES", "NQ"}


@pytest.mark.asyncio
async def test_symbols_query_filters_and_limit(client, monkeypatch):
    """A query substring-filters; limit caps results and flags truncation."""
    monkeypatch.setitem(
        sys.modules,
        "photondata",
        _fake_flexdata({"equities": ["AAPL", "AMZN", "MSFT", "GOOG", "AMD"]}),
    )
    resp = await client.get("/api/data/symbols?provider=flexdata&query=AM")
    assert resp.status_code == 200
    assert set(resp.json()["symbols"]) == {"AMZN", "AMD"}

    capped = await client.get("/api/data/symbols?provider=flexdata&limit=2")
    body = capped.json()
    assert len(body["symbols"]) == 2
    assert body["truncated"] is True


@pytest.mark.asyncio
async def test_symbols_degrade_when_library_missing(client, monkeypatch):
    """When flexdata is not importable, /symbols returns an honest empty listing
    with a reason — never a 500."""
    monkeypatch.delitem(sys.modules, "photondata", raising=False)
    # Make the import fail deterministically regardless of the host env.
    import photondesk.routes.data as data_route_module
    monkeypatch.setattr(data_route_module, "_module_available", lambda name: False)
    resp = await client.get("/api/data/symbols?provider=flexdata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is False
    assert body["symbols"] == []
    assert body["reason"]


@pytest.mark.asyncio
async def test_symbols_local_provider_not_enumerable(client):
    """The local provider is browsed as files, not enumerated as symbols."""
    resp = await client.get("/api/data/symbols?provider=local")
    assert resp.status_code == 200
    body = resp.json()
    assert body["symbols"] == []
    assert body["reason"]


@pytest.mark.asyncio
async def test_symbols_unknown_provider_rejected(client):
    """An unknown provider is rejected with a clear 400."""
    resp = await client.get("/api/data/symbols?provider=bogus")
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_symbols_enumeration_failure_degrades(client, monkeypatch):
    """If the library is importable but enumeration raises, degrade gracefully
    (empty + reason), never 500."""
    broken = types.ModuleType("photondata")

    def boom(*a, **k):
        raise RuntimeError("store offline")

    broken.symbols = boom
    broken.crypto_symbols = boom
    monkeypatch.setitem(sys.modules, "photondata", broken)
    resp = await client.get("/api/data/symbols?provider=flexdata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["symbols"] == []
    assert body["reason"]


# ---------------------------------------------------------------------------
# B9: catalog paging, search, and lazy directories
# ---------------------------------------------------------------------------


@pytest.fixture
def nested_data_dir(data_dir):
    """data_dir plus a sub-directory holding 25 files and an ignored folder."""
    sub = data_dir / "bars"
    sub.mkdir()
    for i in range(25):
        (sub / f"sym{i:02d}.csv").write_text("date,close\n2024-01-02,1.0\n" * (i + 1))
    (sub / "notes.txt").write_text("not data")
    ignored = data_dir / "node_modules"
    ignored.mkdir()
    (ignored / "skip.csv").write_text("date,close\n")
    return data_dir


@pytest.mark.asyncio
async def test_catalog_browse_lists_one_level(client, nested_data_dir):
    """A single data root is opened directly; sub-folders are listed, not walked."""
    page = (await client.get("/api/data/catalog")).json()
    assert page["dir"] == str(nested_data_dir.resolve())
    assert page["parent"] is None
    assert [d["name"] for d in page["dirs"]] == ["bars"]
    assert sorted(f["name"] for f in page["files"]) == ["qqq_daily.csv", "spy_daily.csv"]
    assert page["total"] == 2


@pytest.mark.asyncio
async def test_catalog_browse_subdirectory_pages(client, nested_data_dir):
    sub = str((nested_data_dir / "bars").resolve())
    first = (await client.get("/api/data/catalog", params={"dir": sub, "limit": 10})).json()
    assert first["total"] == 25
    assert first["parent"] == str(nested_data_dir.resolve())
    assert [f["name"] for f in first["files"]] == [f"sym{i:02d}.csv" for i in range(10)]
    last = (
        await client.get("/api/data/catalog", params={"dir": sub, "limit": 10, "offset": 20})
    ).json()
    assert [f["name"] for f in last["files"]] == [f"sym{i:02d}.csv" for i in range(20, 25)]


@pytest.mark.asyncio
async def test_catalog_browse_sort_by_size(client, nested_data_dir):
    sub = str((nested_data_dir / "bars").resolve())
    page = (
        await client.get("/api/data/catalog", params={"dir": sub, "sort": "size", "limit": 3})
    ).json()
    assert [f["name"] for f in page["files"]] == ["sym24.csv", "sym23.csv", "sym22.csv"]


@pytest.mark.asyncio
async def test_catalog_search_is_recursive_and_paged(client, nested_data_dir):
    page = (await client.get("/api/data/catalog", params={"query": "SYM1", "limit": 4})).json()
    assert page["total"] == 10  # sym10..sym19
    assert [f["name"] for f in page["files"]] == ["sym10.csv", "sym11.csv", "sym12.csv", "sym13.csv"]
    assert page["dirs"] == []
    # The query matches below the data root, not the root's own path.
    root_name = nested_data_dir.name
    assert (await client.get("/api/data/catalog", params={"query": root_name})).json()["total"] == 0
    # The ignored folder is never searched.
    skip = (await client.get("/api/data/catalog", params={"query": "skip"})).json()
    assert skip["total"] == 0


@pytest.mark.asyncio
async def test_recursive_catalog_search_stats_only_requested_page(client, data_dir, monkeypatch):
    """A name-only search must not stat every match before returning one page."""
    import photondesk.routes.data as data_route_module
    from photontest.app_services.services.data_catalog import DataCatalog

    catalog = DataCatalog([str(data_dir)])
    monkeypatch.setattr(data_route_module, "_get_catalog", lambda: catalog)
    original = DataCatalog._get_file_info
    stat_count = 0

    def count_file_info(self, path):
        nonlocal stat_count
        stat_count += 1
        return original(self, path)

    monkeypatch.setattr(DataCatalog, "_get_file_info", count_file_info)
    response = await client.get(
        "/api/data/catalog", params={"query": "daily", "limit": 1, "refresh": "true"}
    )

    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert len(response.json()["files"]) == 1
    assert stat_count == 1


@pytest.mark.asyncio
async def test_catalog_search_scoped_to_dir(client, nested_data_dir):
    sub = str((nested_data_dir / "bars").resolve())
    page = (await client.get("/api/data/catalog", params={"query": "daily", "dir": sub})).json()
    assert page["total"] == 0
    page = (await client.get("/api/data/catalog", params={"query": "daily"})).json()
    assert page["total"] == 2


@pytest.mark.asyncio
async def test_catalog_dir_outside_roots_is_rejected(client, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    resp = await client.get("/api/data/catalog", params={"dir": str(outside)})
    assert resp.status_code == 403
    resp = await client.get("/api/data/catalog", params={"dir": "/etc"})
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_catalog_limit_is_capped(client):
    resp = await client.get("/api/data/catalog", params={"limit": 100000})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_catalog_multiple_roots_lists_roots(data_dir, tmp_path_factory, monkeypatch):
    """With several data roots, the top level lists the roots as folders."""
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    other = tmp_path_factory.mktemp("other_root")
    (other / "x.parquet").write_bytes(b"")
    monkeypatch.setenv("PHOTONDESK_DATA_DIRS", f"{data_dir},{other}")
    data_route_module._get_catalog(force_new=True)
    try:
        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            page = (await c.get("/api/data/catalog")).json()
            assert page["dir"] is None
            assert {d["path"] for d in page["dirs"]} == {
                str(data_dir.resolve()), str(other.resolve())
            }
            assert page["files"] == []
            # A root has no parent; the client goes back to the roots list.
            root = (await c.get("/api/data/catalog", params={"dir": str(other)})).json()
            assert root["parent"] is None
            assert [f["name"] for f in root["files"]] == ["x.parquet"]
            # Search covers every root.
            found = (await c.get("/api/data/catalog", params={"recursive": "true"})).json()
            assert found["total"] == 3
    finally:
        data_route_module._catalog = None


@pytest.mark.asyncio
async def test_get_prices_saves_them_and_names_an_unknown_symbol(client, tmp_path, monkeypatch):
    import pandas as pd
    import photontest.data as data_module

    def download(symbol):
        if symbol == "NOPE":
            raise LookupError(f"Yahoo Finance has no prices for {symbol}.")
        index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="date")
        return pd.DataFrame({c: [10.0, 11.0] for c in "OHLCV"}, index=index)

    folder = tmp_path / "yahoo"
    monkeypatch.setattr(data_module, "yahoo_folder", lambda: folder)
    monkeypatch.setattr(data_module, "_download_yahoo", download)
    got = await client.post("/api/data/yahoo", json={"symbols": ["spy", " QQQ", "SPY", ""]})
    assert got.json() == {"symbols": ["SPY", "QQQ"], "start": "2024-01-02", "end": "2024-01-03", "folder": str(folder),
                          "behind": {"SPY": "2024-01-03", "QQQ": "2024-01-03"}}  # neither has the last finished day
    assert sorted(p.name for p in folder.iterdir()) == ["QQQ_1d.parquet", "SPY_1d.parquet"]
    refused = await client.post("/api/data/yahoo", json={"symbols": ["SPY", "NOPE"]})
    assert refused.status_code == 422 and "no prices for NOPE" in refused.json()["detail"]
    assert (await client.post("/api/data/yahoo", json={"symbols": [" "]})).status_code == 422


@pytest.mark.asyncio
async def test_get_prices_names_a_symbol_that_is_a_day_behind(client, tmp_path, monkeypatch):
    import pandas as pd
    import photontest.data as data_module

    days = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date")
    monkeypatch.setattr(data_module, "yahoo_folder", lambda: tmp_path / "yahoo")
    monkeypatch.setattr(data_module, "_utc_now", lambda: pd.Timestamp("2024-01-05 02:00", tz="UTC"))
    monkeypatch.setattr(data_module, "_download_yahoo", lambda symbol: pd.DataFrame(
        {c: 10.0 for c in "OHLCV"}, index=days[:2] if symbol == "QQQ" else days))
    got = (await client.post("/api/data/yahoo", json={"symbols": ["SPY", "QQQ"]})).json()
    assert got["end"] == "2024-01-04" and got["behind"] == {"QQQ": "2024-01-03"}
