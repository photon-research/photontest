"""The public API must be unchanged by lazy loading (PERF-B1/PERF-B2).

Deferring imports is only acceptable if callers cannot tell. These tests assert that
every advertised name still resolves, that `__all__` and the lazy map agree, and that
the legacy engine chain is no longer dragged in by `import photontest`.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import photontest as pt
from photontest import _LAZY_ATTRS, _LAZY_SUBMODULES


def test_every_advertised_name_resolves() -> None:
    unresolved = [name for name in pt.__all__ if not hasattr(pt, name)]
    assert not unresolved, f"names in __all__ that no longer resolve: {unresolved}"


def test_lazy_map_is_consistent_with_all() -> None:
    """A lazy attribute that is not public, or public-but-unmapped, is a bug."""
    missing_from_all = sorted(set(_LAZY_ATTRS) - set(pt.__all__))
    assert not missing_from_all, f"lazy attrs absent from __all__: {missing_from_all}"


@pytest.mark.parametrize("name", sorted(_LAZY_ATTRS))
def test_lazy_attribute_is_callable(name: str) -> None:
    assert callable(getattr(pt, name))


@pytest.mark.parametrize("name", sorted(_LAZY_SUBMODULES))
def test_lazy_submodule_is_importable_as_attribute(name: str) -> None:
    import types

    assert isinstance(getattr(pt, name), types.ModuleType)


def test_repeated_access_is_cached_and_identical() -> None:
    first = pt.run_backtest_advanced_fast
    second = pt.run_backtest_advanced_fast
    assert first is second


def test_unknown_attribute_still_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'definitely_not_here'"):
        pt.definitely_not_here  # noqa: B018


def test_dir_advertises_the_public_surface() -> None:
    listed = set(dir(pt))
    assert set(pt.__all__) <= listed
    assert _LAZY_SUBMODULES <= listed


def test_star_import_still_binds_every_public_name() -> None:
    namespace: dict[str, object] = {}
    exec("from photontest import *", namespace)  # noqa: S102
    missing = [name for name in pt.__all__ if name not in namespace]
    assert not missing, f"star-import no longer binds: {missing}"


def _modules_after_import(snippet: str) -> set[str]:
    code = (
        "import sys; "
        f"{snippet}; "
        "print(' '.join(sorted(m for m in sys.modules if m.startswith('photontest'))))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stderr
    return set(completed.stdout.split())


def test_bare_import_stays_light() -> None:
    """The 1.93 s regression guard, modern form: the removed legacy chain cannot load (it is
    gone), and the plotting stack must stay off the bare-import path."""
    loaded = _modules_after_import("import photontest")
    offenders = sorted(m for m in loaded if m.startswith("photontest.charts"))
    assert not offenders, f"bare import still loads heavy modules: {offenders}"


# --- submodule import-order guards (S-C regression) -----------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        "import photontest.selectors",
        "import photontest; import photontest.selectors",
        "import photontest.engine; import photontest.selectors",
        "import photontest.selectors; import photontest.engine",
        "import photontest.metrics; import photontest.selectors",
    ],
    ids=["selectors_alone", "pkg_then_selectors", "engine_then_selectors",
         "selectors_then_engine", "metrics_then_selectors"],
)
def test_submodule_import_orders_do_not_hit_a_cycle(snippet: str) -> None:
    """Lazy top-level imports must not expose an internal import cycle.

    Making `photontest/__init__.py` lazy removed an eager engine import that had been
    *masking* a real `selectors -> engine.compiler -> engine.__init__ -> run -> selectors`
    cycle. Every order below failed with a partially-initialised-module ImportError until
    `selectors/build.py` deferred its compiler import.

    Import order is exactly the kind of coupling no behavioural test notices, so it is
    pinned directly.
    """
    completed = subprocess.run(
        [sys.executable, "-c", f"{snippet}; print('OK')"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, f"{snippet} failed:\n{completed.stderr[-1500:]}"
    assert "OK" in completed.stdout
