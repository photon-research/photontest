"""Tests for photontest.universe module."""
import pytest
import pandas as pd
import numpy as np
from photontest.universe import select_top_symbols_by_score, get_symbol_scores


def make_test_df(n_symbols=5, n_dates=10, with_qv=False):
    """Create a test DataFrame with MultiIndex(date, symbol)."""
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"SYM{i}" for i in range(n_symbols)]
    
    rows = []
    for i, sym in enumerate(symbols):
        # Different base prices/volumes per symbol
        base_price = 100 * (i + 1)
        base_vol = 1000 * (n_symbols - i)  # Higher volume for lower index
        
        for d in dates:
            row = {
                "date": d,
                "symbol": sym,
                "O": base_price * 0.99,
                "H": base_price * 1.02,
                "L": base_price * 0.98,
                "C": base_price,
                "V": base_vol,
            }
            if with_qv:
                row["QV"] = base_price * base_vol  # Quote volume
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.set_index(["date", "symbol"])
    return df


class TestSelectTopSymbolsByScore:
    """Tests for select_top_symbols_by_score function."""
    
    def test_basic_selection_by_dollar_volume(self):
        """Should select symbols with highest dollar volume."""
        df = make_test_df(n_symbols=5, n_dates=10)
        symbols, stats = select_top_symbols_by_score(df, score_by="avg_dollar_volume", top_n=3)
        
        assert len(symbols) == 3
        assert stats["total_symbols"] == 5
        assert stats["selected_symbols"] == 3
        # SYM0 has lowest price (100) * highest vol (5000) = 500k
        # SYM4 has highest price (500) * lowest vol (1000) = 500k
        # They should be in deterministic order
        assert "SYM" in symbols[0]
    
    def test_top_n_limits_results(self):
        """Should return at most top_n symbols."""
        df = make_test_df(n_symbols=10, n_dates=10)
        symbols, stats = select_top_symbols_by_score(df, top_n=3)
        
        assert len(symbols) == 3
        assert stats["total_symbols"] == 10
    
    def test_coverage_filter(self):
        """Symbols with low coverage should be excluded."""
        df = make_test_df(n_symbols=5, n_dates=10)
        
        # Remove some dates for SYM0
        idx_to_drop = [idx for idx in df.index if idx[1] == "SYM0"][:5]
        df = df.drop(idx_to_drop)
        
        # SYM0 now has 50% coverage, should be excluded with 80% threshold
        symbols, stats = select_top_symbols_by_score(df, min_coverage_pct=0.8, top_n=10)
        
        assert "SYM0" not in symbols
        assert stats["total_symbols"] == 4  # Only 4 passed coverage

    def test_coverage_uses_unique_dates_not_rows(self):
        """Duplicate rows must not inflate coverage above 1."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        rows = []
        # Full coverage symbol: 3 unique dates, 3 rows
        for d in dates:
            rows.append({"date": d, "symbol": "FULL", "C": 100.0, "V": 1000.0})
        # Duplicate-heavy symbol: only 2 unique dates, but 4 rows (duplicates)
        for d in dates[:2]:
            rows.append({"date": d, "symbol": "DUP", "C": 100.0, "V": 1000.0})
            rows.append({"date": d, "symbol": "DUP", "C": 100.0, "V": 1000.0})
        df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
        symbols, stats = select_top_symbols_by_score(df, score_by="coverage", top_n=10, min_coverage_pct=0.9)
        assert symbols == ["FULL"]

    def test_multiindex_level_order_is_handled(self):
        """MultiIndex can be (symbol, date) if names are set."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        rows = []
        for d in dates:
            rows.append({"date": d, "symbol": "A", "C": 100.0, "V": 1000.0})
        for d in dates[:2]:
            rows.append({"date": d, "symbol": "B", "C": 100.0, "V": 1000.0})
        df = pd.DataFrame(rows).set_index(["symbol", "date"]).sort_index()
        symbols, stats = select_top_symbols_by_score(df, score_by="coverage", top_n=10, min_coverage_pct=0.99)
        assert symbols == ["A"]
        assert stats["total_symbols"] == 1
    
    def test_exclude_list(self):
        """Excluded symbols should not appear in results."""
        df = make_test_df(n_symbols=5, n_dates=10)
        symbols, stats = select_top_symbols_by_score(df, top_n=10, exclude=["SYM0", "SYM1"])
        
        assert "SYM0" not in symbols
        assert "SYM1" not in symbols
        assert len(symbols) == 3
    
    def test_score_by_avg_volume(self):
        """Should rank by average volume."""
        df = make_test_df(n_symbols=5, n_dates=10)
        symbols, stats = select_top_symbols_by_score(df, score_by="avg_volume", top_n=2)
        
        # SYM0 has highest volume (5000), SYM1 has second highest (4000)
        assert symbols[0] == "SYM0"
        assert symbols[1] == "SYM1"
    
    def test_score_by_coverage(self):
        """Should rank by coverage when score_by='coverage'."""
        df = make_test_df(n_symbols=3, n_dates=10)
        
        # Remove some dates for SYM0 and SYM1
        idx_sym0 = [idx for idx in df.index if idx[1] == "SYM0"][:3]
        idx_sym1 = [idx for idx in df.index if idx[1] == "SYM1"][:1]
        df = df.drop(idx_sym0 + idx_sym1)
        
        symbols, stats = select_top_symbols_by_score(
            df, score_by="coverage", top_n=3, min_coverage_pct=0.5
        )
        
        # SYM2 has 100%, SYM1 has 90%, SYM0 has 70%
        assert symbols[0] == "SYM2"
        assert symbols[1] == "SYM1"
        assert symbols[2] == "SYM0"
    
    def test_deterministic_tie_breaking(self):
        """Ties should be broken alphabetically."""
        # Create symbols with identical scores
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        rows = []
        for sym in ["BBB", "AAA", "CCC"]:
            for d in dates:
                rows.append({"date": d, "symbol": sym, "C": 100, "V": 1000})
        
        df = pd.DataFrame(rows).set_index(["date", "symbol"])
        symbols, _ = select_top_symbols_by_score(df, score_by="avg_dollar_volume", top_n=3)
        
        # Same score, should be alphabetical
        assert symbols == ["AAA", "BBB", "CCC"]
    
    def test_raises_on_no_passing_symbols(self):
        """Should raise if no symbols pass coverage filter."""
        # Create data where symbols have low coverage relative to total dates
        # One symbol has all dates (setting n_total_dates=10), others have few
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        rows = []
        # SYM_FULL has all 10 dates
        for d in dates:
            rows.append({"date": d, "symbol": "SYM_FULL", "C": 100, "V": 1000})
        # SYM_LOW has only 3 dates (30% coverage)
        for d in dates[:3]:
            rows.append({"date": d, "symbol": "SYM_LOW", "C": 100, "V": 1000})
        
        df = pd.DataFrame(rows).set_index(["date", "symbol"])
        
        # Exclude the full-coverage symbol, leaving only low-coverage ones
        with pytest.raises(ValueError, match="No symbols passed"):
            select_top_symbols_by_score(df, min_coverage_pct=0.99, exclude=["SYM_FULL"])
    
    def test_works_with_symbol_column(self):
        """Should work with 'symbol' as a regular column (not index)."""
        df = make_test_df(n_symbols=3, n_dates=10).reset_index()
        symbols, stats = select_top_symbols_by_score(df, top_n=2)
        
        assert len(symbols) == 2
        assert stats["total_symbols"] == 3
    
    def test_score_by_avg_qv(self):
        """Should use quote volume when available."""
        df = make_test_df(n_symbols=3, n_dates=10, with_qv=True)
        symbols, stats = select_top_symbols_by_score(df, score_by="avg_qv", top_n=2)
        
        assert len(symbols) == 2
        # QV = C * V, so ranking same as dollar volume


class TestGetSymbolScores:
    """Tests for get_symbol_scores function."""
    
    def test_returns_all_symbols(self):
        """Should return scores for all symbols."""
        df = make_test_df(n_symbols=5, n_dates=10)
        scores_df = get_symbol_scores(df)
        
        assert len(scores_df) == 5
        assert "symbol" in scores_df.columns
        assert "score" in scores_df.columns
        assert "coverage" in scores_df.columns
        assert "bar_count" in scores_df.columns
    
    def test_sorted_by_score_desc(self):
        """Results should be sorted by score descending."""
        df = make_test_df(n_symbols=5, n_dates=10)
        scores_df = get_symbol_scores(df, score_by="avg_volume")
        
        # Verify descending order
        scores = scores_df["score"].tolist()
        assert scores == sorted(scores, reverse=True)
    
    def test_coverage_calculation(self):
        """Coverage should be unique dates present / total_dates."""
        df = make_test_df(n_symbols=2, n_dates=10)
        
        # Remove some SYM0 data
        idx_to_drop = [idx for idx in df.index if idx[1] == "SYM0"][:3]
        df = df.drop(idx_to_drop)
        
        scores_df = get_symbol_scores(df)
        
        sym0_row = scores_df[scores_df["symbol"] == "SYM0"].iloc[0]
        sym1_row = scores_df[scores_df["symbol"] == "SYM1"].iloc[0]
        
        assert sym0_row["coverage"] == 0.7  # 7/10
        assert sym1_row["coverage"] == 1.0  # 10/10
        assert sym0_row["bar_count"] == 7
        assert sym1_row["bar_count"] == 10

    def test_coverage_never_exceeds_one_with_duplicates(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        rows = []
        for d in dates:
            rows.append({"date": d, "symbol": "A", "C": 100.0, "V": 1000.0})
        for d in dates[:2]:
            rows.append({"date": d, "symbol": "B", "C": 100.0, "V": 1000.0})
            rows.append({"date": d, "symbol": "B", "C": 100.0, "V": 1000.0})
        df = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
        scores_df = get_symbol_scores(df, score_by="coverage")
        cov_a = float(scores_df[scores_df["symbol"] == "A"]["coverage"].iloc[0])
        cov_b = float(scores_df[scores_df["symbol"] == "B"]["coverage"].iloc[0])
        assert cov_a == 1.0
        assert cov_b == 2.0 / 3.0

    def test_get_symbol_scores_multiindex_order(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        rows = []
        for d in dates:
            rows.append({"date": d, "symbol": "A", "C": 100.0, "V": 1000.0})
        for d in dates[:2]:
            rows.append({"date": d, "symbol": "B", "C": 100.0, "V": 1000.0})
        df = pd.DataFrame(rows).set_index(["symbol", "date"]).sort_index()
        scores_df = get_symbol_scores(df, score_by="coverage")
        cov_a = float(scores_df[scores_df["symbol"] == "A"]["coverage"].iloc[0])
        cov_b = float(scores_df[scores_df["symbol"] == "B"]["coverage"].iloc[0])
        assert cov_a == 1.0
        assert cov_b == 2.0 / 3.0

