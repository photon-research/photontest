from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
import cProfile

from photontest.research.cli import export_scan_result
from photontest.research.scan import ScanSort, ScanSpec, run_scan
from photontest.engine.expression_preparation import prepare_expressions
from photontest.shared_cache import SharedDataCache


def _data() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    closes = {
        "AAA": [1.0, 2.0, 3.0, 4.0, 5.0],
        "BBB": [5.0, 4.0, 3.2, 2.0, 1.0],
        "SPY": [10.0, 11.0, 12.0, 13.0, 14.0],
    }
    rows = []
    for date_index, date in enumerate(dates):
        for symbol in ("AAA", "BBB", "SPY"):
            close = closes[symbol][date_index]
            rows.append((date, symbol, close, close, close, close, 100.0))
    return pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])


def test_scan_ordered_hidden_filter_rank_and_stable_sort() -> None:
    result = run_scan(
        ScanSpec(
            columns={
                "close": "C",
                "_double": "close * 2",
                "rank": "#rank(_double)",
            },
            filter="rank <= 2",
            sort=(ScanSort("date"), ScanSort("rank", ascending=False)),
        ),
        _data(),
    )
    frame = result.to_pandas()
    assert list(frame.columns) == ["date", "symbol", "close", "rank"]
    assert len(frame) == 10
    assert "_double" not in frame
    assert frame.groupby("date")["rank"].apply(list).tolist() == [[2.0, 1.0]] * 5
    assert result.evaluated_expression_count == 4
    mutated = result.frame
    mutated.loc[0, "close"] = -999
    assert result.frame.loc[0, "close"] != -999


def test_scan_warmup_precedes_inclusive_output_slice() -> None:
    result = run_scan(
        ScanSpec(
            columns={"ma": "MA(C, 4)"},
            start="2026-01-04",
            end="2026-01-04",
            sort=(ScanSort("symbol"),),
        ),
        _data(),
    )
    frame = result.to_pandas()
    assert frame["date"].dt.strftime("%Y-%m-%d").unique().tolist() == ["2026-01-04"]
    np.testing.assert_allclose(frame["ma"], [2.5, 3.55, 11.5])


def test_scan_cross_symbol_library_and_empty_schema() -> None:
    spec = ScanSpec(
        columns={"foreign": "Extern($SPY, trend)"},
        filter="foreign > 1000",
    )
    result = run_scan(spec, _data(), library={"trend": "C - C[1]"})
    assert result.row_count == 0
    assert list(result.frame.columns) == ["date", "symbol", "foreign"]


def test_scan_cross_symbol_matrix_matches_strategy_preparation() -> None:
    data = _data()
    cache = SharedDataCache.from_df(data)
    expression = "Extern(SPY, C - C[1])"
    scan = run_scan(ScanSpec(columns={"foreign": expression}), cache)
    strategy = SimpleNamespace(name="same-expression", entry_setup=expression)
    prepared = prepare_expressions([strategy], {}, cache, options={"timeframe": "1d"})
    expected = prepared.generated_matrices[prepared.strategies[0].entry_setup]
    frame = scan.to_pandas()
    rows = np.array([cache.date_to_row[pd.Timestamp(date)] for date in frame["date"]])
    columns = np.array([cache.symbol_to_col[symbol] for symbol in frame["symbol"]])
    np.testing.assert_allclose(
        frame["foreign"], expected[rows, columns], equal_nan=True
    )


@pytest.mark.parametrize("ascending", [True, False])
def test_scan_sort_puts_nan_last_in_both_directions(ascending: bool) -> None:
    result = run_scan(
        ScanSpec(
            columns={"change": "C / C[1] - 1"},
            sort=(ScanSort("change", ascending=ascending),),
        ),
        _data(),
    )
    frame = result.to_pandas()
    assert frame["change"].tail(3).isna().all()
    assert frame["date"].tail(3).dt.strftime("%Y-%m-%d").tolist() == ["2026-01-01"] * 3


@pytest.mark.parametrize(
    "columns, match",
    [
        ({"a": "a + 1"}, "self.reference.*'a'"),
        ({"a": "b + 1", "b": "C"}, "forward reference.*'b'"),
        ({"a": "unknown_value"}, "unknown column 'unknown_value'"),
        ({"a": "TestScan(C)"}, "unsupported TestScan/runtime form"),
        ({"a": "fill_price"}, "unsupported runtime identifier"),
    ],
)
def test_scan_rejects_invalid_dependencies_and_state(
    columns: dict[str, str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_scan(ScanSpec(columns=columns), _data())


def test_scan_rejects_invalid_sort_and_range() -> None:
    with pytest.raises(ValueError, match="Invalid Scan sort key"):
        run_scan(ScanSpec(columns={"close": "C"}, sort=(ScanSort("missing"),)), _data())
    with pytest.raises(ValueError, match="start must be <= end"):
        run_scan(
            ScanSpec(columns={"close": "C"}, start="2026-01-05", end="2026-01-01"),
            _data(),
        )


def test_scan_rejects_duplicate_identity_rows() -> None:
    duplicated = pd.concat([_data(), _data().iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate date/symbol identity"):
        run_scan(ScanSpec(columns={"close": "C"}), duplicated)


def test_scan_csv_and_parquet_round_trip(tmp_path) -> None:
    result = run_scan(
        ScanSpec(columns={"close": "C"}, sort=(ScanSort("date"), ScanSort("symbol"))),
        _data(),
    )
    csv_path = export_scan_result(result, tmp_path / "scan.csv")
    parquet_path = export_scan_result(result, tmp_path / "scan.parquet")
    csv = pd.read_csv(csv_path, parse_dates=["date"])
    parquet = pd.read_parquet(parquet_path)
    assert len(csv) == len(parquet) == result.row_count
    assert csv[["date", "symbol"]].equals(parquet[["date", "symbol"]])
    np.testing.assert_allclose(csv["close"], parquet["close"])


def test_scan_deduplicates_expressions_and_profile_has_no_per_cell_ast_evaluation() -> (
    None
):
    spec = ScanSpec(
        columns={"first": "C * 2", "same": "C * 2", "rank": "#rank(first)"},
        filter="rank <= 2",
    )
    profile = cProfile.Profile()
    result = profile.runcall(run_scan, spec, _data())

    assert result.evaluated_expression_count == 3
    eval_row_calls = sum(
        entry.callcount
        for entry in profile.getstats()
        if getattr(entry.code, "co_name", None) == "eval_row"
    )
    assert eval_row_calls == 0


def test_scan_uses_test_bars_and_completed_daily_data_on_finer_source():
    ends = pd.DatetimeIndex([f'2025-01-{day:02d} {hour:02d}:{minute:02d}Z'
                             for day in (6,7,8) for hour,minute in ((8,30),(9,0),(9,30),(10,0),(10,30),(11,0))])
    prices = [100*day+i for day in (1,2,3) for i in range(1,7)]
    frame = pd.DataFrame({key: prices for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([ends,['A']], names=['date','symbol']))
    frame.attrs.update(timeframe='30m', bar_label='end')
    result = run_scan(ScanSpec(columns={'close':'C','previous':'C[1]', 'daily':'Coarse', 'hour':'Hour'}), frame,
                      # three declared 1h bars per day: a day completes at its own last bar (D17 Q6)
                      options={'timeframe':'1h', 'bars_per_session':3,
                               'data_definitions':{'Coarse':{'expression':'C','bar_size':'1d'}}})
    rows = result.to_pandas()
    assert len(rows) == 9
    assert list(rows['close']) == [102,104,106,202,204,206,302,304,306]
    np.testing.assert_allclose(rows['previous'].iloc[1:4], [102,104,106])
    np.testing.assert_allclose(rows['daily'].iloc[3:6], [106,106,206])
    assert list(rows['hour']) == [9,10,11]*3


def test_scan_start_labels_report_decision_end_and_accept_local_minute_bounds():
    starts = pd.date_range('2025-01-06 08:00', periods=6, freq='30min', tz='UTC')
    frame = pd.DataFrame({key: np.arange(6) + 100. for key in 'OHLCV'},
                         index=pd.MultiIndex.from_product([starts, ['A']], names=['date', 'symbol']))
    frame.attrs.update(timeframe='30m', bar_label='start')
    result = run_scan(ScanSpec(columns={'close': 'C'}, start='2025-01-06 09:30', end='2025-01-06 10:00'),
                      frame, options={'timeframe': '1h'}).to_pandas()
    assert list(result['date']) == [pd.Timestamp('2025-01-06 10:00Z')]
    assert list(result['close']) == [103]
