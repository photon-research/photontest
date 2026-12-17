import pandas as pd
import pytest

from photontest.shared_cache import SharedDataCache


def make_multiindex_df(rows: list[tuple[str, str, float, float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (
            [("2024-01-02", "AAA", 10.0, 10.5, 10.2, 10.4, 1000.0)],
            "OHLC invariants",
        ),
        (
            [("2024-01-02", "AAA", -10.0, 10.5, 9.5, 10.0, 1000.0)],
            "positive prices",
        ),
        (
            [("2024-01-02", "AAA", 10.0, 10.5, 9.5, 10.0, -1.0)],
            "non-negative volume",
        ),
    ],
)
def test_shared_cache_rejects_invalid_ohlcv_rows(rows, match: str) -> None:
    df = make_multiindex_df(rows)

    with pytest.raises(ValueError, match=match):
        SharedDataCache.from_df(df, validation_mode="strict")


def test_shared_cache_validation_can_warn_and_continue() -> None:
    df = make_multiindex_df([("2024-01-02", "AAA", 10.0, 10.5, 10.2, 10.4, 1000.0)])

    with pytest.warns(UserWarning, match="OHLC invariants"):
        cache = SharedDataCache.from_df(df, validation_mode="warn")

    assert cache.C.shape == (1, 1)


def test_shared_cache_validation_can_be_disabled() -> None:
    df = make_multiindex_df([("2024-01-02", "AAA", 10.0, 10.5, 10.2, 10.4, 1000.0)])

    cache = SharedDataCache.from_df(df, validation_mode="off")

    assert cache.C.shape == (1, 1)


@pytest.mark.parametrize("validation_mode", ["strict", "warn", "off"])
@pytest.mark.parametrize("extra_level", [False, True])
def test_shared_cache_rejects_duplicate_semantic_keys(validation_mode: str, extra_level: bool) -> None:
    df = make_multiindex_df([
        ("2024-01-02", "AAA", 10.0, 10.5, 9.5, 10.0, 1000.0),
        ("2024-01-02", "AAA", 11.0, 11.5, 10.5, 11.0, 1000.0),
    ]).reset_index()
    if extra_level:
        df["source"] = ["primary", "secondary"]
        df = df.set_index(["date", "symbol", "source"])
    else:
        df = df.set_index(["date", "symbol"])

    with pytest.raises(ValueError, match="duplicate semantic"):
        SharedDataCache.from_df(df, validation_mode=validation_mode)
