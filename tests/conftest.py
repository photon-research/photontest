from __future__ import annotations

"""
Pytest fixtures and configuration for PhotonTest tests.

This module provides reusable fixtures for common test setup patterns.
"""
import gc
import importlib.util
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import pytest

# One numba compile target when core types differ only in a harmless flag; must run before anything imports numba.
_numba_target_path = Path(__file__).resolve().parents[1] / "tools" / "numba_cpu_target.py"
if _numba_target_path.is_file():
    _numba_target_spec = importlib.util.spec_from_file_location("_numba_cpu_target", _numba_target_path)
    _numba_target = importlib.util.module_from_spec(_numba_target_spec)
    _numba_target_spec.loader.exec_module(_numba_target)
    _numba_target.apply()

import numpy as np
import pandas as pd
import photontest.data as _photontest_data
import photontest.local_security as _local_security


# Test databases skip fsync. On this laptop's disk a protection-fuzz worker spent most of its time waiting for the
# disk (2026-11-13). It changes durability only after an OS crash, never what a test reads; subprocesses keep fsync.
_sqlite_connect = sqlite3.connect


def _connect_without_fsync(*args, **kwargs):
    connection = _sqlite_connect(*args, **kwargs)
    connection.execute("PRAGMA synchronous=OFF")
    return connection


sqlite3.connect = _connect_without_fsync
# The same for the live stores' files (cycle log, account state, checkpoints): an fsync took 40 ms here, a fifth of
# a scheduled-deploy test (2026-11-26). A test that patches os.fsync (a failing disk) still sees its own stub.
os.fsync = lambda fd: None

# Collection imports must never resolve application defaults under the user's
# home directory. Per-test fixtures below narrow these paths further.
_PROCESS_TEST_ROOT = Path(tempfile.gettempdir()) / f"photontest-pytest-{os.getpid()}"
os.environ.setdefault("PHOTONTEST_GUI_DATA_DIR", str(_PROCESS_TEST_ROOT / "gui"))
os.environ.setdefault("PHOTONTEST_LIVE_DATA_DIR", str(_PROCESS_TEST_ROOT / "live"))
os.environ.setdefault(
    "PHOTONTEST_TRIAL_REGISTRY_PATH", str(_PROCESS_TEST_ROOT / "trial_registry.db")
)
# B19: PhotonDesk's database path is bound when photondesk.config is imported,
# so a test that starts the app lifespan would otherwise open (and migrate) the
# owner's ~/.local/share/photondesk database. Force a process-local one.
os.environ["PHOTONDESK_DATA_DIR"] = str(_PROCESS_TEST_ROOT / "photondesk")
os.environ.pop("PHOTONDESK_DB_PATH", None)
# Never the keys and the token of this computer's owner (photontest-live setup).
_local_security.live_settings_path = lambda: _PROCESS_TEST_ROOT / "live.env"
# A large CSV fixture must not fill the owner's CSV load cache; tests that exercise it set their own folder.
os.environ["PHOTONTEST_CSV_CACHE_DIR"] = str(_PROCESS_TEST_ROOT / "csv_cache")
# The made-up downloads below are saved like real ones, so never in the owner's ~/PhotonTest (2026-12-23: a test left 15
# funds with random prices there). Tests with a folder of their own still set it.
_photontest_data.yahoo_folder = lambda: _PROCESS_TEST_ROOT / "yahoo"

# In some monorepo environments we run PhotonTest tests without pytest-asyncio installed.
# PhotonTest's pyproject sets `asyncio_mode=auto`; register the ini key here to avoid
# noisy "Unknown config option" warnings while keeping compatibility if pytest-asyncio
# is later installed (it also registers this ini key).
def pytest_addoption(parser):
    parser.addoption(
        "--run-external-broker",
        action="store_true",
        default=False,
        help="run tests that open an explicitly authorized external broker session",
    )
    parser.addoption(
        "--run-external-host",
        action="store_true",
        default=False,
        help="run tests that affect an explicitly authorized external host",
    )
    try:
        parser.addini(
            "asyncio_mode",
            "pytest-asyncio mode (auto/strict/legacy). Optional when pytest-asyncio not installed.",
            default="auto",
        )
    except Exception:
        pass

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
_HAS_PYTEST_ASYNCIO = importlib.util.find_spec("pytest_asyncio") is not None


def pytest_ignore_collect(collection_path, config):
    """Skip optional-dependency test modules when extras aren't installed."""
    name = getattr(collection_path, "name", None) or getattr(collection_path, "basename", None) or str(collection_path)
    # Some live daemon tests import FastAPI at module import time.
    # Keep non-FastAPI live tests runnable in base environments.
    _FASTAPI_LIVE_TESTS = {
        "test_live_gui_api.py",
        "test_live_export.py",
        "test_live_validation.py",
        "test_live_api_auth.py",
        "test_live_daemon_env_config.py",
        "test_live_daemon_api_signature.py",
        "test_live_daemon_api_threadpool_safety.py",
    }
    if str(name) in _FASTAPI_LIVE_TESTS and not _HAS_FASTAPI:
        return True
    # MCP stdio async tests require pytest-asyncio in addition to mcp
    if str(name).startswith("test_mcp_stdio_") and not _HAS_PYTEST_ASYNCIO:
        return True
    return False


def pytest_collection_modifyitems(config, items):
    run_external_broker = bool(config.getoption("--run-external-broker"))
    run_external_host = bool(config.getoption("--run-external-host"))
    skip_external_broker = pytest.mark.skip(
        reason="external broker tests require --run-external-broker and separate authority"
    )
    skip_external_host = pytest.mark.skip(
        reason="external host tests require --run-external-host and separate authority"
    )
    for item in items:
        if item.get_closest_marker("external_broker") is not None and not run_external_broker:
            item.add_marker(skip_external_broker)
        if item.get_closest_marker("external_host") is not None and not run_external_host:
            item.add_marker(skip_external_host)


FULL_SUITE_LIMIT = 3_000
FULL_SUITE_MESSAGE = (
    "{count} tests collected: this is (nearly) the whole PhotonTest suite, which takes hours and can exhaust a "
    "computer's memory. To check an install, run `photontest doctor` and `photontest reference check`; no tests "
    "are needed. When changing PhotonTest code, run `python tools/test_lane.py changed` or name the test files "
    "(pytest tests/test_x.py). AI agents: do not override this unless the user asks for a full run "
    "(PHOTONTEST_ALLOW_FULL_PYTEST=1)."
)


def full_suite_refusal(count: int, environ=os.environ) -> str | None:
    """The message that stops a bare `pytest tests`; None for a lane run, an explicit opt-in or a small selection."""
    if count <= FULL_SUITE_LIMIT or environ.get("PHOTONTEST_TEST_LANE") or environ.get(
            "PHOTONTEST_ALLOW_FULL_PYTEST") == "1":
        return None
    return FULL_SUITE_MESSAGE.format(count=count)


def pytest_collection_finish(session):
    # Collection leaves some 300,000 long-lived objects (modules, numba, pandas); freezing them keeps every later
    # gc.collect() to the test's own objects. The live engine cycle collects after each step: 90 ms a call
    # unfrozen, 40% of a scheduled-deploy test (2026-11-26). Nothing a test reads changes.
    gc.freeze()
    # Under xdist the controller decides (below), so the message reaches the user instead of a worker crash.
    if session.config.option.collectonly or hasattr(session.config, "workerinput"):  # listing tests runs nothing
        return
    message = full_suite_refusal(len(session.items))
    if message:
        pytest.exit(message, returncode=4)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    """xdist controller: the first worker's collection decides, before any test runs."""
    message = full_suite_refusal(len(ids))
    if message:
        pytest.exit(message, returncode=4)


@pytest.fixture(autouse=True)
def _python_engine_default(monkeypatch):
    """``run_backtest`` without ``core`` runs on Rust since 2026-11-25. Many tests call it without ``core`` as the
    Python reference for a Rust comparison, so tests keep the old Python default; ``core="rust"`` still runs Rust.
    tests/test_rust_default_core.py overrides this fixture to test the real default."""
    from photontest.engine.rust import dispatch

    monkeypatch.setattr(dispatch, "with_engine_default", lambda options: options)


@pytest.fixture(autouse=True)
def _isolate_trial_registry(request, tmp_path, monkeypatch):
    """R1.3: the durable honest-N ``TrialRegistry`` defaults to the real photontest data dir. Point
    every test at a fresh per-test SQLite file so runs don't pollute the user's DB or accumulate N
    across unrelated tests (which would make the overfit-gate verdict non-deterministic). Tests that
    exercise cross-session accumulation pass their OWN ``trial_registry_path`` and so are unaffected by
    this default-path override."""
    monkeypatch.setenv(
        "PHOTONTEST_TRIAL_REGISTRY_PATH", str(tmp_path / "trial_registry.db"))
    # Keep default live-daemon stores isolated as well. Tests that exercise
    # restart persistence reuse this per-test directory through the environment,
    # while tests with an explicit ServiceConfig(data_dir=...) remain unchanged.
    monkeypatch.setenv(
        "PHOTONTEST_LIVE_DATA_DIR", str(tmp_path / "live-default"))
    account_lock_dir = tmp_path / "account-locks"
    account_lock_dir.mkdir()
    monkeypatch.setenv(
        "PHOTONTEST_LIVE_ACCOUNT_LOCK_DIR", str(account_lock_dir)
    )
    monkeypatch.setenv(
        "PHOTONTEST_GUI_DATA_DIR", str(tmp_path / "gui-default"))
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "learn-store"))   # tests never share Learn fits
    # Keep tests from reading or writing the host's shared Binance ban file.
    monkeypatch.setenv("FLEXBT4_CACHE_ROOT", str(tmp_path / "flexbt4-cache"))
    # The singleton may have been created by an earlier test under that test's
    # temporary directory. Recreate it against this test's environment.
    from photontest.app_services.services import portfolio_store

    monkeypatch.setattr(portfolio_store, "_store", None)


@pytest.fixture(autouse=True)
def _isolate_unmarked_yfinance(request, monkeypatch):
    """Keep the non-network lane deterministic while preserving feature coverage."""
    if request.node.get_closest_marker("network") is not None:
        return
    if importlib.util.find_spec("yfinance") is None:
        return
    import photontest.data as data
    import yfinance as yf_module

    class SyntheticTicker:
        def __init__(self, symbol):
            self.ticker = str(symbol)

        def history(
            self, *, start=None, end=None, period="1y", interval="1d", **_kwargs
        ):
            frame = data._synthetic_series_for_yf(
                self.ticker,
                start=start,
                end=end,
                period=period,
                interval=interval,
            )
            if start is None and end is None:
                frame = frame.copy()
                frame.index = pd.date_range(
                    end=pd.Timestamp("2024-12-31"), periods=len(frame), freq="B"
                )
            provider_frame = frame.rename(
                columns={
                    "O": "Open", "H": "High", "L": "Low",
                    "C": "Close", "V": "Volume",
                }
            ).drop(columns=["symbol"])
            provider_frame.index.name = "Date"
            return provider_frame

    def synthetic_download(tickers, *, start=None, end=None, period="1y", interval="1d", **_kwargs):
        if isinstance(tickers, str):
            symbols = [item for item in tickers.replace(",", " ").split() if item]
        else:
            symbols = [str(item) for item in tickers]
        effective_end = end or pd.Timestamp.today().normalize()
        frames = {}
        for symbol in symbols:
            frame = data._synthetic_series_for_yf(
                symbol,
                start=start,
                end=effective_end,
                period=period,
                interval=interval,
            )
            provider_frame = frame.rename(
                columns={
                    "O": "Open", "H": "High", "L": "Low",
                    "C": "Close", "V": "Volume",
                }
            ).drop(columns=["symbol"])
            provider_frame.index.name = "Date"
            frames[symbol] = provider_frame
        if len(frames) == 1:
            return next(iter(frames.values()))
        return pd.concat(frames, axis=1)

    monkeypatch.setattr(data.yf, "Ticker", SyntheticTicker)
    monkeypatch.setattr(yf_module, "Tickers", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(yf_module, "download", synthetic_download)


@pytest.fixture
def sample_ohlcv_data():
    """Generate sample OHLCV data for testing (20 bars)."""
    np.random.seed(42)
    n = 20
    dates = pd.date_range('2023-01-01', periods=n, freq='D')
    base = 100 + np.random.randn(n).cumsum()
    return pd.DataFrame({
        'O': base + np.random.randn(n) * 0.5,
        'H': base + np.abs(np.random.randn(n)) * 1.5,
        'L': base - np.abs(np.random.randn(n)) * 1.5,
        'C': base + np.random.randn(n) * 0.5,
        'V': (np.random.rand(n) * 1e6 + 1e5).astype(int),
    }, index=dates)


@pytest.fixture
def sample_ohlcv_large():
    """Generate larger sample OHLCV data for testing (500 bars)."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range('2022-01-01', periods=n, freq='D')
    base = 100 + np.random.randn(n).cumsum()
    return pd.DataFrame({
        'O': base + np.random.randn(n) * 0.5,
        'H': base + np.abs(np.random.randn(n)) * 1.5,
        'L': base - np.abs(np.random.randn(n)) * 1.5,
        'C': base + np.random.randn(n) * 0.5,
        'V': (np.random.rand(n) * 1e6 + 1e5).astype(int),
    }, index=dates)


@pytest.fixture
def sample_2d_array():
    """Generate 2D numpy array for indicator testing (100 bars x 10 symbols)."""
    np.random.seed(42)
    D, N = 100, 10
    return np.random.randn(D, N).cumsum(axis=0) + 100


@pytest.fixture
def sample_constant_array():
    """Generate constant 2D array for edge case testing."""
    return np.full((50, 5), 100.0, dtype=np.float64)


@pytest.fixture
def sample_nan_array():
    """Generate 2D array with NaN values for NaN handling tests."""
    arr = np.random.randn(50, 5).cumsum(axis=0) + 100
    arr[:5, :] = np.nan  # Leading NaN
    arr[20:25, 2] = np.nan  # NaN in middle
    return arr.astype(np.float64)


@pytest.fixture(scope='session')
def np_dtype():
    """Standard numpy float dtype for tests."""
    return np.float64


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live_killswitch_explicit: test manages the live kill-switch default itself "
        "(opt out of the deactivated-by-default test baseline; keeps the production halted default)",
    )
