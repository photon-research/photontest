"""Processes that compile at the same time share Numba's store on disk: none may run the code another one stored."""

import numpy as np

import photontest.engine  # noqa: F401  (it sets up the store)
from numba.core.caching import IndexDataCacheFile


def _store(folder, stamp):
    return IndexDataCacheFile(str(folder), "compare-1.py3", stamp)


def test_two_processes_that_save_at_once_keep_their_own_code(tmp_path, monkeypatch):
    first, second = _store(tmp_path, "now"), _store(tmp_path, "now")
    monkeypatch.setattr(second, "_load_index", dict)  # it read the empty list before the first one wrote it
    save_data = first._save_data

    def save_data_after_the_other(name, data):
        second.save("greater", "code of greater")
        save_data(name, data)

    monkeypatch.setattr(first, "_save_data", save_data_after_the_other)
    first.save("equal", "code of equal")
    for key in ("equal", "greater"):
        assert _store(tmp_path, "now").load(key) in (None, f"code of {key}")  # None: it is compiled again


def test_code_of_an_older_source_is_never_read_for_the_new_one(tmp_path, monkeypatch):
    _store(tmp_path, "old").save("greater", "old code of greater")
    new = _store(tmp_path, "new")
    monkeypatch.setattr(new, "_save_data", lambda name, data: None)  # the list is written, the code not yet
    new.save("equal", "code of equal")
    assert _store(tmp_path, "new").load("equal") is None


def test_the_store_still_serves_compiled_code(tmp_path):
    store = _store(tmp_path, "now")
    store.save(("sig", ("target", "cpu"), np.float64), [1, 2])
    store.save("other", [3])
    assert _store(tmp_path, "now").load(("sig", ("target", "cpu"), np.float64)) == [1, 2]
    assert _store(tmp_path, "now").load("other") == [3]
