"""The state digest must see every bit that can change results."""
from __future__ import annotations

import numpy as np

from photontest.engine.state_digest import StateDigester, state_digest


def test_float_bit_patterns_are_distinguished() -> None:
    values = [0.0, -0.0, np.nan, np.inf, -np.inf, np.float32(1.0), 1.0]
    digests = {state_digest(v) for v in values}
    assert len(digests) == len(values)
    assert state_digest(np.array([np.nan])) != state_digest(np.array([np.inf]))
    assert state_digest(np.array([0.0])) != state_digest(np.array([-0.0]))


def test_arrays_include_dtype_and_shape() -> None:
    a = np.zeros(4, dtype=np.float64)
    assert state_digest(a) != state_digest(a.astype(np.float32))
    assert state_digest(a) != state_digest(a.reshape(2, 2))
    assert state_digest(np.asfortranarray(np.arange(6.0).reshape(2, 3))) == state_digest(
        np.arange(6.0).reshape(2, 3)
    )
    objects = np.array(["a", "", "b"], dtype=object)
    assert state_digest(objects) != state_digest(np.array(["a", "b", ""], dtype=object))


def test_dict_order_and_nested_records_count() -> None:
    assert state_digest({"a": 1, "b": 2}) != state_digest({"b": 2, "a": 1})
    assert state_digest([{"x": 1.0}]) != state_digest([{"x": 1.0 + 1e-15}])


def test_records_changed_after_append_change_the_digest() -> None:
    digester = StateDigester()
    trades = [{"bar": 1, "exit": None}]
    before = digester.digest(trades)
    trades[0]["exit"] = 5.0
    assert digester.digest(trades) != before
    assert digester.digest(trades) == state_digest(trades)


def test_dataclass_and_object_fields_are_included() -> None:
    from dataclasses import dataclass

    @dataclass
    class Box:
        values: np.ndarray
        label: str

    assert state_digest(Box(np.zeros(2), "a")) != state_digest(Box(np.zeros(2), "b"))
    assert state_digest(Box(np.zeros(2), "a")) != state_digest(Box(np.ones(2), "a"))
