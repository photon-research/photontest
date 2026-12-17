"""Parity gap case 1206: the per-array own-bar index cache is shared by the setup-pool threads.

Once the cache holds 32 entries, ``own_rows_of`` sweeps it for dead arrays. A thread inserting during that sweep
must not raise ``dictionary changed size during iteration``.
"""
from __future__ import annotations

import sys
import threading

import numpy as np

from photontest.own_bars import own_rows_of


def test_own_rows_of_survives_threads_past_the_prune_threshold():
    errors: list[BaseException] = []
    start = threading.Barrier(4)

    def work() -> None:
        start.wait()
        try:
            for _ in range(3000):
                close = np.ones((6, 2))
                close[2, 0] = np.nan  # a gappy symbol, so the index is real
                own_rows_of(close)
        except BaseException as exc:  # noqa: BLE001 - the test reports any thread error
            errors.append(exc)

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(old)
    assert not errors, repr(errors[0])
