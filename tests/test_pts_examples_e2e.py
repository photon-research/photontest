"""E2E tests for .pts example files.

Validates that every example file in examples/dsl_strategies/pts/:
1. Parses without errors
2. Produces expected strategy count and structure
3. Round-trips through writer -> parser with identical semantics
4. Passes schema validation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.run import run_backtest
from photontest.pts_parser import parse_pts, parse_pts_file
from photontest.pts_writer import write_pts
from photontest.config_schema import validate_portfolio_dict, has_errors

EXAMPLES_DIR = Path(__file__).parent.parent / "examples" / "dsl_strategies" / "pts"
PTS_FILES = sorted(EXAMPLES_DIR.glob("*.pts"))


@pytest.fixture(params=PTS_FILES, ids=[f.stem for f in PTS_FILES])
def pts_file(request: pytest.FixtureRequest) -> Path:
    return request.param


def _run(cfg: dict, symbols: list[str], core: str) -> list[dict]:
    """The trades of a file's strategies with its own settings, on made-up daily bars."""
    days = pd.bdate_range("2020-01-01", periods=700)
    moves = np.random.default_rng(4).normal(0.0004, 0.015, (len(days), len(symbols)))
    close = 100.0 * np.exp(np.cumsum(moves, axis=0)).ravel()
    frame = pd.DataFrame({"O": close, "H": close * 1.005, "L": close * 0.995, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"]))
    options = {**cfg["engine_options"], "library": cfg.get("library", {}), "parameters": cfg.get("parameters", {}),
               "core": core, "liquidate_on_end": True}
    results = run_backtest(build_advanced_strategies_from_config(PortfolioConfig.from_dict(cfg)), frame,
                           cfg.get("initial_capital", 100_000.0), options)
    results = results if isinstance(results, list) else [results]
    return [trade for result in results if result["name"] != "PORTFOLIO" for trade in result["trades"]]


def test_order_state_and_caps_trades_up_to_its_limits() -> None:
    cfg, _ = parse_pts_file(EXAMPLES_DIR / "order_state_and_caps.pts")
    assert len(_run(cfg, ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], "python")) == 4


# ---------------------------------------------------------------------------
# Generic tests that run on ALL .pts example files
# ---------------------------------------------------------------------------
class TestAllExamples:
    def test_parses_without_errors(self, pts_file: Path) -> None:
        cfg, notes = parse_pts_file(pts_file)
        errors = [n for n in notes if n.level == "error"]
        assert not errors, f"{pts_file.name}: {errors}"
        assert cfg["name"]
        assert len(cfg["strategies"]) >= 1

    def test_all_strategies_have_entry_exit(self, pts_file: Path) -> None:
        cfg, _ = parse_pts_file(pts_file)
        for s in cfg["strategies"]:
            if s.get("position_mode") == "target":
                assert s.get("quantity_expr"), f"{pts_file.name}/{s['name']}: missing target formula"
                continue
            assert s.get(
                "entry_setup"
            ), f"{pts_file.name}/{s['name']}: missing entry_setup"
            assert s.get("exit_rule"), f"{pts_file.name}/{s['name']}: missing exit_rule"

    def test_round_trip_preserves_semantics(self, pts_file: Path) -> None:
        src, _ = parse_pts_file(pts_file)
        txt = write_pts(src)
        dst, notes = parse_pts(txt)
        errors = [n for n in notes if n.level == "error"]
        assert not errors, f"{pts_file.name} round-trip errors: {errors}"
        assert len(dst["strategies"]) == len(src["strategies"])
        for a, b in zip(src["strategies"], dst["strategies"]):
            assert a["name"] == b["name"]
            assert a.get("entry_setup") == b.get("entry_setup")
            assert a.get("exit_rule") == b.get("exit_rule")
            assert a.get("side") == b.get("side")
            assert a.get("max_positions") == b.get("max_positions")
            if a.get("quantity") is not None:
                assert a["quantity"] == pytest.approx(b.get("quantity", 0))

    def test_schema_validation_passes(self, pts_file: Path) -> None:
        cfg, _ = parse_pts_file(pts_file)
        _, notes = validate_portfolio_dict(cfg, source=pts_file.name)
        errors = [n for n in notes if n.level == "error"]
        assert not errors, f"{pts_file.name} schema errors: {errors}"


# ---------------------------------------------------------------------------
# Example A: ETF Trend Momentum -- specific assertions
# ---------------------------------------------------------------------------
class TestETFTrendMomentum:
    @pytest.fixture(autouse=True)
    def _load(self) -> None:
        self.cfg, self.notes = parse_pts_file(EXAMPLES_DIR / "etf_trend_momentum.pts")

    def test_portfolio_metadata(self) -> None:
        assert self.cfg["name"] == "ETF Trend Momentum"
        assert self.cfg["initial_capital"] == 100000.0
        assert "SPY" in self.cfg["data_source"]

    def test_settings_use_arrays(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["use_arrays_single"] is True
        assert eo["use_arrays_multi"] is True

    def test_data_expressions_in_library(self) -> None:
        lib = self.cfg["library"]
        assert "trend_up" in lib
        assert "mom_strong" in lib
        assert "vol_ok" in lib

    def test_parameters(self) -> None:
        assert self.cfg["parameters"]["stop_pct"] == pytest.approx(0.08)

    def test_strategy_count_and_names(self) -> None:
        names = [s["name"] for s in self.cfg["strategies"]]
        assert names == ["Absolute Momentum", "Low-Vol Momentum"]

    def test_template_applied(self) -> None:
        for s in self.cfg["strategies"]:
            assert s["side"] == "long"
            assert s["max_positions"] == 5
            assert s["quantity"] == pytest.approx(0.20)
            assert s["exit_stop"] == "fill_price * (1 - stop_pct)"
            assert s["slippage"] == "0.001 * fill_price"


# ---------------------------------------------------------------------------
# Example B: SP500 Research Portfolio -- specific assertions
# ---------------------------------------------------------------------------
class TestSP500Research:
    @pytest.fixture(autouse=True)
    def _load(self) -> None:
        self.cfg, self.notes = parse_pts_file(
            EXAMPLES_DIR / "sp500_research_portfolio.pts"
        )

    def test_engine_options(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["flexdata_universe"] == "sp500"
        assert eo["timeframe"] == "1d"
        assert eo["price_on_market"] == "open"
        assert eo["use_arrays_single"] is True

    def test_data_and_library_merged(self) -> None:
        lib = self.cfg["library"]
        assert lib["regime"] == "C > MA(C, 200)"
        assert lib["min_volume"] == "100000"

    def test_strategy_count(self) -> None:
        assert len(self.cfg["strategies"]) == 4

    def test_inheritance_chain_12m_momentum(self) -> None:
        s = next(s for s in self.cfg["strategies"] if s["name"] == "12m Momentum")
        assert s["side"] == "long"  # From Momentum
        assert s["max_positions"] == 20  # From Base
        assert s["quantity"] == pytest.approx(0.05)  # From Base
        assert s["exit_stop"] == "fill_price * (1 - stop_pct)"  # From Base
        assert "EndOfMonth" in s["entry_setup"]  # From Momentum

    def test_strategy_to_strategy_inheritance(self) -> None:
        """RSI Dip Conservative inherits from RSI Dip Buy."""
        parent = next(s for s in self.cfg["strategies"] if s["name"] == "RSI Dip Buy")
        child = next(
            s for s in self.cfg["strategies"] if s["name"] == "RSI Dip Conservative"
        )
        # Inherited from parent
        assert child["exit_rule"] == parent["exit_rule"]
        assert child["setup_score"] == parent["setup_score"]
        assert child["side"] == parent["side"]
        # Overridden
        assert child["entry_setup"] != parent["entry_setup"]
        assert child["max_positions"] != parent["max_positions"]
        assert child["quantity"] != parent["quantity"]


# ---------------------------------------------------------------------------
# Example C: Long-Short Equity -- specific assertions
# ---------------------------------------------------------------------------
class TestLongShortEquity:
    @pytest.fixture(autouse=True)
    def _load(self) -> None:
        self.cfg, self.notes = parse_pts_file(EXAMPLES_DIR / "long_short_equity.pts")

    def test_engine_options(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["shared_cash"] is True
        assert eo["allocator_mode"] == "realtest"

    def test_strategy_count(self) -> None:
        assert len(self.cfg["strategies"]) == 4

    def test_long_strategies(self) -> None:
        long_strats = [s for s in self.cfg["strategies"] if s["side"] == "long"]
        assert len(long_strats) == 2
        for s in long_strats:
            assert s["slippage"] == "0.001 * fill_price"  # From Base

    def test_short_strategies(self) -> None:
        short_strats = [s for s in self.cfg["strategies"] if s["side"] == "short"]
        assert len(short_strats) == 2
        for s in short_strats:
            assert s["slippage"] == "0.001 * fill_price"  # From Base

    def test_long_sleeve_exit_stop(self) -> None:
        s = next(s for s in self.cfg["strategies"] if s["name"] == "Momentum Long")
        assert s["exit_stop"] == "fill_price * (1 - long_stop)"
        assert s["max_positions"] == 5

    def test_short_sleeve_exit_stop(self) -> None:
        s = next(
            s for s in self.cfg["strategies"] if s["name"] == "Mean Reversion Short"
        )
        assert s["exit_stop"] == "fill_price * (1 + short_stop)"
        assert s["max_positions"] == 3

    def test_dip_buy_overrides_sleeve_defaults(self) -> None:
        s = next(s for s in self.cfg["strategies"] if s["name"] == "Dip Buy Long")
        assert s["max_positions"] == 3  # Overrides LongSleeve's 5
        assert s["quantity"] == pytest.approx(0.08)  # Overrides LongSleeve's 10%

    def test_data_expressions_shared(self) -> None:
        lib = self.cfg["library"]
        assert "uptrend" in lib
        assert "overbought" in lib
        assert "oversold" in lib
        assert "strong_mom" in lib
        assert "weak_mom" in lib


# ---------------------------------------------------------------------------
# Example D: Intraday Opening Range -- specific assertions
# ---------------------------------------------------------------------------
class TestIntradayOpeningRange:
    @pytest.fixture(autouse=True)
    def _load(self) -> None:
        self.cfg, self.notes = parse_pts_file(
            EXAMPLES_DIR / "intraday_opening_range.pts"
        )

    def test_intraday_settings(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["timeframe"] == "5m"
        assert eo["bars_per_session"] == 78
        assert "gap_aware_exits" not in eo
        assert (
            eo["use_prev_bar_for_entries"] is True
        )  # Completed-bar observation -> next-open entry

    def test_strategy_count(self) -> None:
        assert len(self.cfg["strategies"]) == 2

    def test_long_and_short_sides(self) -> None:
        sides = {s["side"] for s in self.cfg["strategies"]}
        assert sides == {"long", "short"}

    def test_template_applied_to_both(self) -> None:
        for s in self.cfg["strategies"]:
            assert s["max_positions"] == 2
            assert s["quantity"] == pytest.approx(0.25)
            assert s["slippage"] == "0.0005 * fill_price"

    def test_data_expressions(self) -> None:
        lib = self.cfg["library"]
        assert "or_high" in lib
        assert "or_low" in lib
        assert "session_late" in lib
        assert "eod" in lib

    def test_parameters(self) -> None:
        assert self.cfg["parameters"]["or_buffer"] == pytest.approx(0.001)


# ---------------------------------------------------------------------------
# Example E: Realistic Equity Portfolio -- Phase A+B features
# ---------------------------------------------------------------------------
class TestRealisticEquityPortfolio:
    @pytest.fixture(autouse=True)
    def _load(self) -> None:
        self.cfg, self.notes = parse_pts_file(
            EXAMPLES_DIR / "realistic_equity_portfolio.pts"
        )

    def test_no_parse_errors(self) -> None:
        errors = [n for n in self.notes if n.level == "error"]
        assert not errors, errors

    def test_portfolio_metadata(self) -> None:
        assert self.cfg["name"] == "Realistic Equity Portfolio"
        assert self.cfg["initial_capital"] == 500000.0

    def test_commission_settings(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["entry_fee_rate"] == pytest.approx(0.0005)
        assert eo["exit_fee_rate"] == pytest.approx(0.0005)
        assert eo["commission_fixed"] == pytest.approx(1.0)
        assert eo["fee_model"] == "commission"

    @pytest.mark.parametrize("core", ["python", "rust_only"])
    def test_it_trades_and_charges_its_fees(self, core: str) -> None:
        trades = _run(self.cfg, sorted(self.cfg["data_source"].partition(":")[2].split(",")), core)
        assert {trade["side"] for trade in trades} == {"long", "short"} and len(trades) > 50
        assert min(trade["entry_commission"] for trade in trades) > 1.0  # 1.00 and 0.05% of the value, on each side

    def test_ambiguity(self) -> None:
        assert self.cfg["engine_options"]["ambiguity_mode"] == "stop"

    def test_same_symbol_side_aware_setting_is_supported_false(self) -> None:
        assert self.cfg["engine_options"]["max_same_symbol_side_aware"] is False

    def test_exposure_limits(self) -> None:
        eo = self.cfg["engine_options"]
        assert eo["max_net_exposure"] == 600_000
        assert eo["max_gross_exposure"] == 900_000
        assert eo["allow_opposite_same_sym"] is True

    def test_max_same_symbol(self) -> None:
        eo = self.cfg["engine_options"]
        # f0b33670 removed unread MaxSameSymbol from the public options schema and example.
        assert "max_same_symbol_limit" not in eo
        assert eo["max_same_symbol_side_aware"] is False

    def test_strategy_count(self) -> None:
        assert len(self.cfg["strategies"]) == 3

    def test_multi_using_long_sleeve(self) -> None:
        """LongSleeve uses Sizing + RiskControl; strategies inherit via LongSleeve."""
        s = next(s for s in self.cfg["strategies"] if s["name"] == "Trend Following")
        assert s["side"] == "long"
        assert s["slippage"] == "0.001 * fill_price"  # From Sizing
        assert s["exit_stop"] == "fill_price * (1 - stop_long)"  # From RiskControl
        assert s["quantity"] == pytest.approx(0.08)  # From LongSleeve
        assert s["max_positions"] == 6  # From LongSleeve

    def test_short_sleeve_single_using(self) -> None:
        """ShortSleeve uses only Sizing (not RiskControl), defines own ExitStop."""
        s = next(s for s in self.cfg["strategies"] if s["name"] == "Overvalued Short")
        assert s["side"] == "short"
        assert s["slippage"] == "0.001 * fill_price"  # From Sizing
        assert s["exit_stop"] == "fill_price * (1 + stop_short)"  # ShortSleeve's own
        assert s["quantity"] == pytest.approx(0.06)

    def test_dip_buyer_overrides(self) -> None:
        s = next(s for s in self.cfg["strategies"] if s["name"] == "Dip Buyer")
        assert s["max_positions"] == 4  # Overrides LongSleeve's 6

    def test_data_and_library(self) -> None:
        lib = self.cfg["library"]
        assert "uptrend" in lib
        assert "overbought" in lib
        assert lib["min_adv"] == "500000"

    def test_round_trip_preserves_phase_a_settings(self) -> None:
        txt = write_pts(self.cfg)
        cfg2, notes = parse_pts(txt)
        errors = [n for n in notes if n.level == "error"]
        assert not errors, errors
        eo1, eo2 = self.cfg["engine_options"], cfg2["engine_options"]
        # f0b33670 removed MaxSameSymbol from the example's supported settings.
        for key in (
            "entry_fee_rate",
            "exit_fee_rate",
            "commission_fixed",
            "fee_model",
            "ambiguity_mode",
            "max_net_exposure",
            "max_gross_exposure",
        ):
            assert eo1[key] == eo2.get(key), f"Round-trip mismatch on {key}"
