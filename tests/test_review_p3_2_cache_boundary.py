"""A cache construction bug must reach the caller unchanged."""
import pandas as pd
import pytest

from photontest.engine.run import coerce_to_cache
from photontest.shared_cache import SharedDataCache


def test_cache_constructor_typeerror_is_not_replaced_by_fallback(monkeypatch):
    frame = pd.DataFrame(
        {"O": [10.0], "H": [11.0], "L": [9.0], "C": [10.0], "V": [100.0]},
        index=pd.MultiIndex.from_product(
            [pd.date_range("2024-01-01", periods=1), ["AAA"]], names=["date", "symbol"]
        ),
    )
    error = TypeError("cache builder internal bug")
    def broken(cls, *args, **kwargs):
        raise error
    monkeypatch.setattr(SharedDataCache, "from_df", classmethod(broken))
    with pytest.raises(TypeError) as raised:
        coerce_to_cache(frame)
    assert raised.value is error
