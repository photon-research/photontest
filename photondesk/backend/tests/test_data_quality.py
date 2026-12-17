"""Tests for data quality analysis endpoint."""

import os
import sys
import tempfile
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


@pytest.fixture()
def data_dir(tmp_path):
    """A temp dir registered as a catalog data directory, holding a sample CSV."""
    csv_path = tmp_path / "test.csv"
    csv_path.write_text(
        "Date,Open,High,Low,Close,Volume,Symbol\n"
        "2024-01-01,100,105,99,104,1000000,AAPL\n"
        "2024-01-02,104,108,103,107,1200000,AAPL\n"
        "2024-01-01,200,210,195,,500000,MSFT\n"
        "2024-01-02,205,215,200,212,600000,MSFT\n"
    )
    return tmp_path


@pytest.fixture()
def sample_csv(data_dir):
    return str(data_dir / "test.csv")


@pytest.fixture
async def client(data_dir):
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        init_db(db_path)
        conn = get_connection(db_path)
        main_module._session_store = SessionStore(conn)

        # Restrict the catalog to data_dir so the path-traversal guard allows it.
        os.environ["PHOTONDESK_DATA_DIRS"] = str(data_dir)
        data_route_module._catalog = None
        catalog = data_route_module._get_catalog(force_new=True)
        catalog.scan(force=True)

        transport = ASGITransport(app=main_module.app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)


@pytest.mark.asyncio
async def test_quality_check_returns_report(client, sample_csv):
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 200
    body = resp.json()
    assert "row_count" in body
    assert "column_count" in body
    assert "missing_values" in body
    assert body["row_count"] == 4
    assert body["column_count"] == 7


@pytest.mark.asyncio
async def test_quality_check_detects_missing_values(client, sample_csv):
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 200
    body = resp.json()
    # The Close column has 1 missing value (MSFT row with empty Close)
    assert "Close" in body["missing_values"]
    assert body["missing_values"]["Close"] >= 1


@pytest.mark.asyncio
async def test_quality_check_detects_symbols(client, sample_csv):
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 200
    body = resp.json()
    assert "AAPL" in body["symbols"]
    assert "MSFT" in body["symbols"]


@pytest.mark.asyncio
async def test_quality_check_404_for_missing_file(client, data_dir):
    # Missing file INSIDE the allowed dir -> 404: it passes the allowlist (403)
    # check, then fails the existence (404) check. The allowlist runs first now
    # (FF4), but an in-allowlist path can't be 403, so this remains a 404.
    resp = await client.post(
        "/api/data/quality", json={"path": str(data_dir / "nonexistent.csv")}
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Path-traversal / arbitrary-file-read security tests (F2)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quality_inside_allowed_dir_succeeds(client, sample_csv):
    """A file inside the catalog data dir is analyzed (200)."""
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 200
    assert resp.json()["row_count"] == 4


@pytest.mark.asyncio
async def test_quality_outside_allowed_dir_returns_403(data_dir):
    """A real file outside all catalog data dirs is rejected with 403."""
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
        # A legit-looking CSV in a completely separate temp dir (not data_dir).
        outside_file = Path(outside_tmp) / "secrets.csv"
        outside_file.write_text("secret,value\npassword,hunter2\n")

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
            resp = await c.post("/api/data/quality", json={"path": str(outside_file)})

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    detail = resp.json()["detail"].lower()
    assert "denied" in detail or "outside" in detail


@pytest.mark.asyncio
async def test_quality_missing_file_outside_allowed_dir_returns_403(data_dir):
    """A MISSING path outside the allowlist returns 403, not 404 (FF4).

    The allowlist (403) check now runs BEFORE the existence (404) check, so a
    crafted out-of-tree path can no longer be used as a file-existence oracle:
    both existing and missing out-of-tree paths return the same 403.
    """
    import photondesk.main as main_module
    import photondesk.routes.data as data_route_module

    with tempfile.TemporaryDirectory() as db_tmp, tempfile.TemporaryDirectory() as outside_tmp:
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
            resp = await c.post("/api/data/quality", json={"path": str(missing_outside)})

        conn.close()
        main_module._session_store = None
        data_route_module._catalog = None
        os.environ.pop("PHOTONDESK_DATA_DIRS", None)

    assert resp.status_code == 403
    detail = resp.json()["detail"].lower()
    assert "denied" in detail or "outside" in detail


@pytest.mark.asyncio
async def test_quality_max_rows_rejects_zero(client, sample_csv):
    """max_rows is bounded (ge=1): 0 is rejected as a validation error (422)."""
    resp = await client.post(
        "/api/data/quality", json={"path": sample_csv, "max_rows": 0}
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_quality_max_rows_rejects_above_cap(client, sample_csv):
    """max_rows is bounded (le=1_000_000): an over-cap value is rejected (422)."""
    resp = await client.post(
        "/api/data/quality", json={"path": sample_csv, "max_rows": 1_000_001}
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_quality_parquet_respects_row_cap(client, data_dir):
    """An oversized parquet is NOT loaded fully: the cap limits rows read."""
    import pandas as pd

    n = 5000
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=n, freq="min").astype(str),
            "Close": range(n),
        }
    )
    pq_path = data_dir / "big.parquet"
    # Many small row-groups so the cap can stop early.
    df.to_parquet(pq_path, row_group_size=100)

    resp = await client.post(
        "/api/data/quality", json={"path": str(pq_path), "max_rows": 250}
    )
    assert resp.status_code == 200
    body = resp.json()
    # Capped: must not load all 5000 rows.
    assert body["row_count"] <= 250 + 100  # allow one trailing row-group boundary
    assert body["row_count"] < n


@pytest.mark.asyncio
async def test_quality_caps_columns(client, data_dir):
    """A pathologically wide file is column-capped to bound work/response size."""
    import pandas as pd

    wide = pd.DataFrame({f"c{i}": [1, 2, 3] for i in range(2000)})
    wide_path = data_dir / "wide.csv"
    wide.to_csv(wide_path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(wide_path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["column_count"] <= 1000
    assert len(body["columns"]) <= 1000


# ---------------------------------------------------------------------------
# X20 — OHLC sanity checks
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quality_ohlc_sanity_clean(client, sample_csv):
    """A clean OHLC file reports detected=True and zero violations."""
    resp = await client.post("/api/data/quality", json={"path": sample_csv})
    assert resp.status_code == 200
    sanity = resp.json()["ohlc_sanity"]
    assert sanity["detected"] is True
    assert sanity["high_lt_low"] == 0
    assert sanity["high_not_max"] == 0
    assert sanity["low_not_min"] == 0
    assert sanity["negative_prices"] == 0
    assert sanity["total_violations"] == 0


@pytest.mark.asyncio
async def test_quality_ohlc_sanity_detects_violations(client, data_dir):
    """Bad OHLC rows are counted: high<low, high not the max, low not the min, negatives."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            # row 1: high < low (90 < 95)
            # row 2: close (130) above high (120) -> high_not_max
            # row 3: open (40) below low (50) -> low_not_min
            # row 4: negative low
            "Open": [100, 110, 40, 100],
            "High": [90, 120, 70, 105],
            "Low": [95, 100, 50, -5],
            "Close": [98, 130, 65, 102],
        }
    )
    path = data_dir / "bad_ohlc.csv"
    df.to_csv(path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(path)})
    assert resp.status_code == 200
    sanity = resp.json()["ohlc_sanity"]
    assert sanity["detected"] is True
    assert sanity["high_lt_low"] == 1  # row 1
    assert sanity["high_not_max"] >= 1  # row 2 (close above high)
    assert sanity["low_not_min"] >= 1  # row 3 (open below low)
    assert sanity["negative_prices"] >= 1  # row 4
    assert sanity["total_violations"] >= 4


@pytest.mark.asyncio
async def test_quality_ohlc_sanity_not_detected_without_columns(client, data_dir):
    """A non-OHLC file reports detected=False rather than raising."""
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    path = data_dir / "no_ohlc.csv"
    df.to_csv(path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(path)})
    assert resp.status_code == 200
    sanity = resp.json()["ohlc_sanity"]
    assert sanity["detected"] is False
    assert sanity["total_violations"] == 0


# ---------------------------------------------------------------------------
# X20 — intraday-aware date_gaps
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quality_date_gaps_intraday_continuous(client, data_dir):
    """Continuous intraday bars (no missing bars) report zero gaps despite many
    same-day timestamps — the daily 3-day heuristic would mislabel this."""
    import pandas as pd

    # 3 trading days of 1-minute bars, continuous within each day.
    n = 60 * 3
    ts = pd.date_range("2024-01-01 09:30", periods=n, freq="min")
    df = pd.DataFrame({"datetime": ts.astype(str), "Close": range(n)})
    path = data_dir / "intraday.csv"
    df.to_csv(path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["date_gaps"] == 0
    assert body["is_intraday"] is True


@pytest.mark.asyncio
async def test_quality_date_gaps_intraday_detects_missing_bars(client, data_dir):
    """A missing chunk of intraday bars is reported as a gap (frequency-aware)."""
    import pandas as pd

    ts = list(pd.date_range("2024-01-01 09:30", periods=120, freq="min"))
    # Drop a contiguous block to create one interior gap.
    del ts[40:70]
    df = pd.DataFrame({"datetime": [str(t) for t in ts], "Close": range(len(ts))})
    path = data_dir / "intraday_gap.csv"
    df.to_csv(path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_intraday"] is True
    assert body["date_gaps"] >= 1


@pytest.mark.asyncio
async def test_quality_date_gaps_daily_unchanged(client, data_dir):
    """Daily data with a >3-day hole still reports a gap and is not intraday."""
    import pandas as pd

    dates = ["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-11"]
    df = pd.DataFrame({"Date": dates, "Close": [1, 2, 3, 4]})
    path = data_dir / "daily_gap.csv"
    df.to_csv(path, index=False)

    resp = await client.post("/api/data/quality", json={"path": str(path)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_intraday"] is False
    assert body["date_gaps"] >= 1


