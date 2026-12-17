"""Learn fit store (``photontest/learn/store.py``): exact round trips, damaged files as misses, atomic saves, the LRU
trim, ``off`` and ``clean``."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from photontest.learn import store
from photontest.learn.learners import fit, predict

ROOT = Path(__file__).resolve().parents[1]


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _panel(seed: int, binary: bool, rows: int = 2000, features: int = 3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, features)).astype(np.float32)
    X[rng.random((rows, features)) < 0.05] = np.nan
    y = 0.5 * np.nan_to_num(X[:, 0]) + 0.3 * np.nan_to_num(X[:, 1]) + rng.standard_normal(rows)
    w = rng.uniform(0.5, 1.5, rows)
    return X, ((y > 0).astype(float) if binary else y), w


def _fits(model: str, binary: bool, count: int = 2):
    out = []
    for seed in range(count):
        X, y, w = _panel(seed, binary)
        out.append(fit(model, X, y, w, binary=binary, seed=seed + 1))
    return out


def _file(key: str) -> Path:
    return store.store_dir() / f"{key}.json.gz"


CASES = [("ridge", False), ("logistic", True), ("trees", False), ("trees", True)]


@pytest.mark.parametrize("model,binary", CASES)
def test_round_trip_is_exact_and_predictions_are_bit_identical(model: str, binary: bool) -> None:
    if model == "trees":
        pytest.importorskip("lightgbm")
    key = _key(f"round trip {model} {binary}")
    models = _fits(model, binary)
    meta = {"used": 3999, "capped": False}
    assert store.load(key) is None
    store.save(key, models, meta)
    got = store.load(key)
    assert got is not None
    loaded, got_meta = got
    assert got_meta == meta
    assert len(loaded) == len(models)
    X, _, _ = _panel(99, binary)
    for before, after in zip(models, loaded):
        assert (after.model, after.binary, after.rows, after.converged) == (before.model, before.binary, before.rows,
                                                                           before.converged)
        if model == "trees":
            assert after.booster is not None and after.mean is None
        else:
            for name in ("mean", "scale", "coef"):
                assert getattr(after, name).dtype == np.float64
                assert np.array_equal(getattr(after, name), getattr(before, name))
            assert after.intercept == before.intercept
        with np.errstate(invalid="ignore"):          # rows with a missing feature forecast NaN
            a, b = predict(before, X), predict(after, X)
        assert a.tobytes() == b.tobytes()


def test_the_store_follows_the_environment_on_every_call(tmp_path, monkeypatch) -> None:
    key = _key("moves")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "one"))
    store.save(key, _fits("ridge", False, 1), {})
    assert (tmp_path / "one" / f"{key}.json.gz").is_file()
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "two"))
    assert store.store_dir() == tmp_path / "two"
    assert store.load(key) is None


def test_the_default_location_is_the_learn_fits_cache_folder(tmp_path, monkeypatch) -> None:
    from photontest.utils import paths

    monkeypatch.delenv("PHOTONTEST_LEARN_STORE")
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path / "data"))
    paths.clear_data_dir_cache()
    try:
        assert store.store_dir() == tmp_path / "data" / "learn_fits"
    finally:
        paths.clear_data_dir_cache()


def _damage_cases(raw: bytes) -> dict[str, bytes]:
    doc = json.loads(gzip.decompress(raw))
    other = dict(doc, key=_key("someone else"))
    return {
        "truncated": raw[: len(raw) // 2],
        "garbage": b"not a gzip file at all",
        "empty": b"",
        "bad json": gzip.compress(b"{\"key\": "),
        "wrong key": gzip.compress(json.dumps(other).encode()),
        "wrong format": gzip.compress(json.dumps(dict(doc, format=-1)).encode()),
        "missing models": gzip.compress(json.dumps({k: v for k, v in doc.items() if k != "models"}).encode()),
    }


@pytest.mark.parametrize("case", ["truncated", "garbage", "empty", "bad json", "wrong key", "wrong format",
                                  "missing models"])
def test_a_damaged_file_is_a_miss_and_is_deleted(case: str) -> None:
    key = _key(f"damaged {case}")
    store.save(key, _fits("ridge", False, 1), {"used": 1})
    path = _file(key)
    path.write_bytes(_damage_cases(path.read_bytes())[case])
    assert store.load(key) is None
    assert not path.exists()
    store.save(key, _fits("ridge", False, 1), {"used": 1})     # and the next run writes it again
    assert store.load(key) is not None


def test_a_truncated_trees_file_never_reaches_lightgbm_or_aborts(tmp_path) -> None:
    pytest.importorskip("lightgbm")
    key = _key("truncated trees")
    store.save(key, _fits("trees", False, 1), {})
    path = _file(key)
    raw = path.read_bytes()
    folder = store.store_dir()
    code = f"""
import os
os.environ["PHOTONTEST_LEARN_STORE"] = {str(folder)!r}
from pathlib import Path
from photontest.learn import store
path = Path({str(path)!r})
raw = Path({str(tmp_path / 'raw')!r}).read_bytes()
for cut in (len(raw) // 4, len(raw) // 2, len(raw) - 9, len(raw) - 1):
    path.write_bytes(raw[:cut])
    assert store.load({key!r}) is None, cut
    assert not path.exists(), cut
print("ok")
"""
    (tmp_path / "raw").write_bytes(raw)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_concurrent_saves_of_one_key_leave_one_whole_file() -> None:
    pytest.importorskip("lightgbm")
    key = _key("concurrent")
    entries = [(_fits("trees", False, 1), {"writer": n}) for n in range(4)]

    def work(n: int):
        models, meta = entries[n % len(entries)]
        store.save(key, models, meta)
        return store.load(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(32)))
    assert all(result is not None for result in results)
    loaded, meta = store.load(key)
    assert meta["writer"] in range(4) and len(loaded) == 1
    assert sorted(p.name for p in store.store_dir().iterdir()) == [f"{key}.json.gz"]


def _set_age(path: Path, seconds_ago: float) -> None:
    stamp = time.time() - seconds_ago
    os.utime(path, (stamp, stamp))


def test_evict_drops_the_least_recently_used_fits_first(monkeypatch) -> None:
    keys = [_key(f"lru {n}") for n in range(4)]
    for n, key in enumerate(keys):
        store.save(key, _fits("ridge", False, 1), {"n": n})
        _set_age(_file(key), 1000 - n * 100)        # keys[0] is the oldest
    assert store.load(keys[0]) is not None           # a hit makes it the newest
    sizes = {key: _file(key).stat().st_size for key in keys}
    folder = store.store_dir()
    old_tmp, new_tmp = folder / f"{keys[1]}.a1b2c3d4.tmp", folder / f"{keys[2]}.b_x9y8z7.tmp"   # dead saves
    old_tmp.write_bytes(b"x")
    new_tmp.write_bytes(b"y")
    _set_age(old_tmp, 2 * 3600)
    _set_age(new_tmp, 60)
    keep = sizes[keys[0]] + sizes[keys[3]] + 2       # room for the two most recently used, plus the young temp file
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", repr(keep / 1e9))
    with pytest.warns(UserWarning):                  # this test's own saves are bigger than the tiny cap
        store.evict()
    left = {p.name for p in folder.iterdir()}
    assert left == {f"{keys[0]}.json.gz", f"{keys[3]}.json.gz", new_tmp.name}


def test_evict_keeps_everything_under_the_cap_and_ignores_files_already_gone(monkeypatch) -> None:
    keys = [_key(f"cap {n}") for n in range(3)]
    for key in keys:
        store.save(key, _fits("ridge", False, 1), {})
    store.evict()                                    # the 2 GB default
    assert all(_file(key).exists() for key in keys)
    real_stat = Path.stat
    gone = _file(keys[1])

    def flaky(self, *args, **kwargs):              # another process trims the same file first
        if self == gone and os.path.exists(gone):
            os.unlink(gone)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", "0")
    store.evict()
    assert list(store.store_dir().iterdir()) == []


def test_evict_warns_when_one_run_alone_is_bigger_than_the_cap(monkeypatch) -> None:
    store.evict()                                    # start a fresh run count
    for n in range(2):
        store.save(_key(f"big {n}"), _fits("ridge", False, 1), {})
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", repr(100 / 1e9))
    with pytest.warns(UserWarning, match="PHOTONTEST_LEARN_STORE_MAX_GB"):
        store.evict()
    store.save(_key("small"), _fits("ridge", False, 1), {})
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", "2")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store.evict()


def test_off_writes_nothing(tmp_path, monkeypatch) -> None:
    from photontest.utils import paths

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    monkeypatch.setenv("PHOTONTEST_DATA_DIR", str(tmp_path / "data"))
    paths.clear_data_dir_cache()
    try:
        before = sorted(tmp_path.rglob("*"))
        key = _key("off")
        assert store.store_dir() is None
        store.save(key, _fits("ridge", False, 1), {})
        assert store.load(key) is None
        store.evict()
        assert store.clean() == (0, 0)
        assert sorted(tmp_path.rglob("*")) == before
    finally:
        paths.clear_data_dir_cache()


def test_clean_deletes_the_store_and_counts_fits_and_bytes() -> None:
    keys = [_key(f"clean {n}") for n in range(3)]
    for key in keys:
        store.save(key, _fits("ridge", False, 1), {})
    tmp = store.store_dir() / f"{keys[0]}.c3d4e5f6.tmp"
    tmp.write_bytes(b"abc")
    total = sum(_file(key).stat().st_size for key in keys) + 3
    assert store.clean() == (3, total)
    assert list(store.store_dir().iterdir()) == []
    assert store.clean() == (0, 0)


def test_a_key_must_be_a_plain_hex_digest() -> None:
    with pytest.raises(ValueError):
        store.save("../escape", [], {})
    with pytest.raises(ValueError):
        store.load("a/b")


# --- only the store's own files, checked entries, a store that never stops a run ---------------------------------


def test_clean_and_evict_touch_only_the_files_the_store_writes(monkeypatch) -> None:
    folder = store.store_dir()
    keys = [_key(f"own {n}") for n in range(2)]
    others = [folder / name for name in ("notes.tmp", "backup.json.gz", f"{keys[1]}.json.gz.bak", "readme.txt",
                                         f"{'A' * 64}.json.gz")]

    def fill() -> Path:
        for key in keys:
            store.save(key, _fits("ridge", False, 1), {})
        own_tmp = folder / f"{keys[0]}.k3_x9q2a.tmp"        # the name a save that died leaves
        for path in [own_tmp, *others]:
            path.write_bytes(b"keep")
            _set_age(path, 2 * 3600)
        return own_tmp

    fill()
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", "0")
    with pytest.warns(UserWarning):                  # this test's own saves are bigger than the zero cap
        store.evict()
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in others)
    own_tmp = fill()
    total = sum(_file(key).stat().st_size for key in keys) + own_tmp.stat().st_size
    assert store.clean() == (2, total)
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in others)


def _rewrite(key: str, change) -> None:
    """Apply ``change`` to the stored document of ``key`` and write it back as a whole, valid file."""
    path = _file(key)
    doc = json.loads(gzip.decompress(path.read_bytes()))
    change(doc)
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))


def _set(field: str, value):
    def change(doc):
        doc["models"][0][field] = value
    return change


def _drop(field: str):
    def change(doc):
        del doc["models"][0][field]
    return change


ENTRY_CASES = {  # name: (model, binary, change)
    "unknown learner": ("ridge", False, _set("model", "forest")),
    "binary is not a flag": ("ridge", False, _set("binary", "no")),
    "ridge marked yes/no": ("ridge", False, _set("binary", True)),
    "logistic marked numeric": ("logistic", True, _set("binary", False)),
    "negative rows": ("ridge", False, _set("rows", -1)),
    "rows not a whole number": ("ridge", False, _set("rows", 2.5)),
    "coef one short": ("ridge", False, lambda doc: doc["models"][0].update(coef=doc["models"][0]["coef"][:-1])),
    "mean is a matrix": ("ridge", False, lambda doc: doc["models"][0].update(mean=[doc["models"][0]["mean"]])),
    "no intercept": ("logistic", True, _drop("intercept")),
    "intercept is text": ("ridge", False, _set("intercept", "0.1")),
    "trees without its checksum": ("trees", False, _drop("sha256")),
    "trees with another checksum": ("trees", True, _set("sha256", "0" * 64)),
    "trees without model text": ("trees", False, _drop("booster")),
    "a model that is not an object": ("ridge", False, lambda doc: doc["models"].__setitem__(0, [1, 2])),
}


@pytest.mark.parametrize("case", list(ENTRY_CASES))
def test_an_entry_with_another_structure_is_a_miss_and_is_deleted(case: str) -> None:
    model, binary, change = ENTRY_CASES[case]
    if model == "trees":
        pytest.importorskip("lightgbm")
    key = _key(f"entry {case}")
    store.save(key, _fits(model, binary, 1), {"used": 2000, "capped": False})
    assert store.load(key) is not None
    _rewrite(key, change)
    assert store.load(key) is None
    assert not _file(key).exists()


def test_a_hit_the_caller_rejects_is_a_miss_and_is_deleted() -> None:
    key = _key("caller check")
    store.save(key, _fits("ridge", False, 2), {"used": 4000, "capped": False})
    seen = []

    def check(models, meta):
        seen.append((len(models), meta))
        raise ValueError("not the entry this key needs")

    assert store.load(key, check=check) is None
    assert seen == [(2, {"used": 4000, "capped": False})] and not _file(key).exists()
    store.save(key, _fits("ridge", False, 2), {"used": 4000, "capped": False})
    assert store.load(key, check=lambda models, meta: None) is not None


def test_tree_text_cut_inside_a_valid_file_never_reaches_lightgbm(tmp_path) -> None:
    pytest.importorskip("lightgbm")
    key = _key("cut tree text")
    store.save(key, _fits("trees", False, 1), {})
    path = _file(key)
    (tmp_path / "raw").write_bytes(path.read_bytes())
    code = f"""
import gzip, json, os
os.environ["PHOTONTEST_LEARN_STORE"] = {str(store.store_dir())!r}
from pathlib import Path
from photontest.learn import store
path = Path({str(path)!r})
doc = json.loads(gzip.decompress(Path({str(tmp_path / 'raw')!r}).read_bytes()))
text = doc["models"][0]["booster"]
for cut in (len(text) // 4, len(text) // 2, len(text) - 9, len(text) - 1):
    doc["models"][0]["booster"] = text[:cut]
    path.write_bytes(gzip.compress(json.dumps(doc).encode()))
    assert store.load({key!r}) is None, cut
    assert not path.exists(), cut
print("ok")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_a_file_that_cannot_be_read_is_a_miss() -> None:
    key = _key("unreadable")
    store.save(key, _fits("ridge", False, 1), {})
    path = _file(key)
    path.chmod(0)
    try:
        assert store.load(key) is None
    finally:
        path.chmod(0o600)
    store.save(key, _fits("ridge", False, 1), {})   # a save replaces it
    assert store.load(key) is not None


@pytest.mark.parametrize("value", ["2GB", "lots", "-1", "nan"])
def test_a_bad_size_cap_warns_and_uses_the_default(monkeypatch, value) -> None:
    key = _key(f"cap {value}")
    store.save(key, _fits("ridge", False, 1), {})
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE_MAX_GB", value)
    with pytest.warns(UserWarning, match=f"PHOTONTEST_LEARN_STORE_MAX_GB={value!r}.*default"):
        store.evict()
    assert _file(key).exists()                         # the 2 GB default keeps it


def test_a_linear_entry_with_a_zero_scale_is_a_miss(tmp_path, monkeypatch):
    import gzip

    from photontest.learn import learners
    import json as _json

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "s"))
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 1)).astype(np.float32)
    fitted = learners.fit("ridge", X, rng.normal(size=50), np.ones(50), binary=False, seed=1)
    key = "c" * 64
    store.save(key, [fitted], {"used": 50, "capped": False})
    path = store.store_dir() / f"{key}.json.gz"
    entry = _json.loads(gzip.decompress(path.read_bytes()))
    entry["models"][0]["scale"] = [0.0]
    path.write_bytes(gzip.compress(_json.dumps(entry).encode()))
    assert store.load(key) is None
    assert not path.exists()


def test_clean_leaves_a_key_named_backup_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "s"))
    folder = store.store_dir()
    folder.mkdir(parents=True, exist_ok=True)
    other = folder / ("d" * 64 + ".backup.tmp")
    other.write_text("keep")
    store.clean()
    assert other.exists()
