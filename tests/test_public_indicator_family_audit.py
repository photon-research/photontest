from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from tests.engine_fixtures import make_ohlcv


ROOT = Path(__file__).resolve().parents[1]
_MATRIX_PATH_CANDIDATES = (
    ROOT / "docs/reference/dsl/DSL_INDICATOR_COVERAGE_MATRIX.md",
    ROOT / "docs/specs/DSL_INDICATOR_COVERAGE_MATRIX.md",
)
MATRIX_PATH = next((path for path in _MATRIX_PATH_CANDIDATES if path.exists()), _MATRIX_PATH_CANDIDATES[0])


@dataclass(frozen=True)
class RuntimeCase:
    ind_id: str
    expression: str


@dataclass(frozen=True)
class AliasCase:
    ind_id: str
    label: str
    expression: str


PUBLIC_FIRST_CLASS_CASES = (
    RuntimeCase("IND-001", "MA(C, 5) == MA(C, 5)"),
    RuntimeCase("IND-002", "EMA(C, 5) == EMA(C, 5)"),
    RuntimeCase("IND-003", "WMA(C, 5) == WMA(C, 5)"),
    RuntimeCase("IND-004", "DEMA(C, 5) == DEMA(C, 5)"),
    RuntimeCase("IND-005", "TEMA(C, 5) == TEMA(C, 5)"),
    RuntimeCase("IND-006", "VWMA(C, 5) == VWMA(C, 5)"),
    RuntimeCase("IND-007", "RSI(5) == RSI(5)"),
    RuntimeCase("IND-008", "ROC(C, 5) == ROC(C, 5)"),
    RuntimeCase("IND-009", "CCI(5) == CCI(5)"),
    RuntimeCase("IND-010", "ADX(5) == ADX(5) & PDI(5) == PDI(5) & MDI(5) == MDI(5)"),
    RuntimeCase("IND-011", "STOC(5, 3) == STOC(5, 3)"),
    RuntimeCase(
        "IND-012",
        "MACD(5, 10) == MACD(5, 10) & MACDS(5, 10, 4) == MACDS(5, 10, 4) & MACDH(5, 10, 4) == MACDH(5, 10, 4)",
    ),
    RuntimeCase("IND-013", "OBV(5) == OBV(5)"),
    RuntimeCase("IND-014", "ATR(5) == ATR(5)"),
    RuntimeCase("IND-015", "StdDev(C, 5) == StdDev(C, 5)"),
    RuntimeCase(
        "IND-016",
        "BBTOP(5, 2) >= BBBOT(5, 2) & BBMID(5, 2) == BBMID(5, 2) & BBPct(5, 2) == BBPct(5, 2) & BBWidth(5, 2) == BBWidth(5, 2)",
    ),
    RuntimeCase(
        "IND-017",
        "Highest(H, 5) == Highest(H, 5) & HighestBars(H, 5) >= 0 & SinceHigh(H, 5) >= 0",
    ),
    RuntimeCase(
        "IND-018",
        "Lowest(L, 5) == Lowest(L, 5) & LowestBars(L, 5) >= 0 & SinceLow(L, 5) >= 0",
    ),
    RuntimeCase("IND-019", "Sum(C, 5) == Sum(C, 5)"),
    RuntimeCase("IND-020", "PercentRank(C, 5) == PercentRank(C, 5)"),
    RuntimeCase(
        "IND-021",
        "Slope(C, 5) == Slope(C, 5) & LinReg(C, 5) == LinReg(C, 5) & Correl(C, O, 5) == Correl(C, O, 5) & Median(C, 5) == Median(C, 5)",
    ),
    RuntimeCase(
        "IND-021a",
        "CorrelAvg(True, C, 5) == CorrelAvg(True, C, 5) & CorrelMin(True, C, 5) <= CorrelMax(True, C, 5)",
    ),
    RuntimeCase("IND-022", "TR() == TR() & TrueRange() == TrueRange()"),
    RuntimeCase("IND-023", "VolRank(5) == VolRank(5) & VolRank(V, 5) == VolRank(V, 5)"),
    RuntimeCase("IND-024", "PercentRankN(90, C - O, 5) == PercentRankN(90, C - O, 5)"),
    RuntimeCase("IND-025", "KER(5) == KER(5)"),
    RuntimeCase("IND-026", "ATHC() == ATHC()"),
    RuntimeCase("IND-027", "HMA(5) == HMA(5)"),
    RuntimeCase("IND-028", "KAMA(5) == KAMA(5)"),
    RuntimeCase("IND-029", "CRSI(3, 2, 20) == CRSI(3, 2, 20)"),
    RuntimeCase("IND-030", "SAR(0.02, 0.2) == SAR(0.02, 0.2)"),
    RuntimeCase("IND-031", "SuperTrend(7, 3) == SuperTrend(7, 3)"),
    RuntimeCase("IND-032", "STOCHRSI(14, 14, 3) == STOCHRSI(14, 14, 3)"),
    RuntimeCase("IND-033", "MFI(14) == MFI(14)"),
    RuntimeCase("IND-034", "KCTOP(5, 2) >= KCBOT(5, 2) & KCMID(5, 2) == KCMID(5, 2)"),
    RuntimeCase("IND-035", "HVOL(5) == HVOL(5) & NATR(5) == NATR(5)"),
    RuntimeCase("IND-036", "DCTOP(5) >= DCBOT(5) & DCMID(5) == DCMID(5)"),
    RuntimeCase("IND-037", "Beta(C, O, 5) == Beta(C, O, 5)"),
    RuntimeCase(
        "IND-038",
        "RankN(1, C, 5) == RankN(1, C, 5) & RSquared(C, 5) == RSquared(C, 5) & Spearman(C, O, 5) == Spearman(C, O, 5) & Skewness(C, 5) == Skewness(C, 5) & Kurtosis(C, 5) == Kurtosis(C, 5) & StdErr(C, 5) == StdErr(C, 5) & StdErr(C, O, 5) == StdErr(C, O, 5) & SumSQ(C, 5) == SumSQ(C, 5)",
    ),
    RuntimeCase("IND-039", "ADL() == ADL()"),
    RuntimeCase("IND-040", "CMF(5) == CMF(5)"),
    RuntimeCase(
        "IND-041",
        "CDF(C - O) == CDF(C - O) & ICDF(0.95) == ICDF(0.95) & MinN(2, C, O, H) == MinN(2, C, O, H)",
    ),
    RuntimeCase(
        "IND-042",
        "PVT() == PVT() & EOM(5) == EOM(5) & VO(5, 10) == VO(5, 10) & ChaikinOsc(3, 10) == ChaikinOsc(3, 10)",
    ),
)


ALIAS_FLOW_CASES = (
    AliasCase("IND-001", "ma20_shorthand", "MA20 == MA20"),
    AliasCase("IND-002", "ema10_shorthand", "EMA10 == EMA10"),
    AliasCase("IND-007", "rsi14_shorthand", "RSI14 == RSI14"),
    AliasCase("IND-007", "rsif_alias", "RSIF(C, 5) == RSIF(C, 5)"),
    AliasCase("IND-008", "roc30_shorthand", "ROC30 == ROC30"),
    AliasCase("IND-009", "cci20_shorthand", "CCI20 == CCI20"),
    AliasCase("IND-014", "avgtr_alias", "AvgTR(5) == AvgTR(5)"),
    AliasCase("IND-015", "stdev_alias", "StDev(C, 5) == StDev(C, 5)"),
    AliasCase("IND-016", "bollinger_rt_spelling", "BBTop(5, 2) >= BBBot(5, 2) & BBMid(5, 2) == BBMid(5, 2)"),
    AliasCase("IND-017", "hhv_alias", "HHV(H, 5) == HHV(H, 5)"),
    AliasCase("IND-018", "llv_alias", "LLV(L, 5) == LLV(L, 5)"),
    AliasCase("IND-022", "truerange_alias", "TR() == TrueRange()"),
    AliasCase("IND-027", "havg_alias", "HAvg(C, 5) == HAvg(C, 5)"),
    AliasCase("IND-030", "sarf_alias", "SarF(0.02, 0.2) == SarF(0.02, 0.2)"),
    AliasCase("IND-034", "keltner_legacy_alias", "KBTop(5, 2) >= KBBot(5, 2)"),
)


@pytest.fixture(scope="module")
def market_data():
    return make_ohlcv(n_bars=120, symbols=("AAA", "BBB"), seed=20260416)


def _public_first_class_rows() -> set[str]:
    rows: set[str] = set()
    for line in MATRIX_PATH.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| IND-"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 10:
            continue
        if cells[7] == "Public supported" and cells[8].startswith("First-class public"):
            rows.add(cells[0])
    return rows


def _run_runtime_flow(expression: str, market_data, label: str) -> dict:
    strategy = AdvancedStrategy(
        name=label,
        side="long",
        entry_setup=expression,
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    return run_backtest_photon(strategy, market_data, 1000.0, {"engine": "photon"})


def test_public_indicator_runtime_cases_match_public_matrix():
    expected = _public_first_class_rows()
    actual = {case.ind_id for case in PUBLIC_FIRST_CLASS_CASES}
    assert actual == expected


@pytest.mark.parametrize("case", PUBLIC_FIRST_CLASS_CASES, ids=lambda case: case.ind_id)
def test_public_indicator_family_runtime_flow(case: RuntimeCase, market_data):
    out = _run_runtime_flow(case.expression, market_data, f"audit_{case.ind_id.lower()}")

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == f"audit_{case.ind_id.lower()}"
    assert len(out["equity_curve"]) == 120
    # These are now two independently-computed series rather than one object under two
    # keys: `equity_curve` is the account curve and `equity_curve_alloc` the gross
    # per-strategy attribution column (G-1). With no costs configured they are the same
    # series mathematically, but not bit-identical, so this compares values.
    assert out["equity_curve_alloc"] == pytest.approx(out["equity_curve"], rel=1e-9)


@pytest.mark.parametrize(
    "case",
    ALIAS_FLOW_CASES,
    ids=lambda case: f"{case.ind_id}_{case.label}",
)
def test_public_indicator_alias_runtime_flow(case: AliasCase, market_data):
    out = _run_runtime_flow(case.expression, market_data, f"alias_{case.label}")

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == f"alias_{case.label}"
    assert len(out["equity_curve"]) == 120
