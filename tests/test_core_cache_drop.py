"""The core's stale-kernel cache drop covers NUMBA_CACHE_DIR as well as __pycache__."""
from __future__ import annotations


def test_stale_kernel_cache_drop_covers_numba_cache_dir(monkeypatch, tmp_path) -> None:
    # An upgrade that changes a kernel helper module but not kernel.py must not reload the
    # kernel's old machine code from NUMBA_CACHE_DIR either.
    from numba import config
    from numba.core.caching import _CacheLocator

    import photontest.engine.core as core
    from photontest.engine.core import kernel

    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    numba_dir = tmp_path / _CacheLocator.get_suitable_cache_subpath(kernel.__file__)
    numba_dir.mkdir()
    stale = numba_dir / "kernel.run_bars-8114.py312.nbi"
    stale.write_text("old")
    core._drop_stale_kernel_cache()
    assert not stale.exists() and (numba_dir / "core_sources.stamp").is_file()
    stale.write_text("current")
    core._drop_stale_kernel_cache()  # unchanged sources keep the cache
    assert stale.exists()


def test_target_planner_change_invalidates_compiled_kernel(monkeypatch, tmp_path) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from numba import config
    from numba.core.caching import _CacheLocator

    import photontest.engine.core as core
    from photontest.engine.core import kernel

    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    numba_dir = tmp_path / _CacheLocator.get_suitable_cache_subpath(kernel.__file__)
    core._drop_stale_kernel_cache()
    stale = numba_dir / "kernel.run_bars-old.py312.nbi"
    stale.write_text("compiled with the old target planner")
    original_stat = Path.stat
    planner = Path(core.__file__).with_name("target_plan.py")

    def edited_stat(path, *args, **kwargs):
        value = original_stat(path, *args, **kwargs)
        if path == planner:
            return SimpleNamespace(st_mtime_ns=value.st_mtime_ns + 1, st_size=value.st_size)
        return value

    monkeypatch.setattr(Path, "stat", edited_stat)
    core._drop_stale_kernel_cache()
    assert not stale.exists()
