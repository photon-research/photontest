"""``real_engine_default``: the core a user gets without naming one (``tests/conftest.py`` keeps the old Python default
for the suite), for tests that run the shipped examples. Import the fixture where it is used."""
import pytest

from photontest.engine.rust import dispatch

_REAL = dispatch.with_engine_default  # at import, before any test's fixture replaces it


@pytest.fixture
def real_engine_default(monkeypatch):
    monkeypatch.setattr(dispatch, "with_engine_default", _REAL)
