"""Parity comparisons preserve trade pieces and check exposed accounting."""
from copy import deepcopy
import math

import pytest

from photontest.engine.rust.compare import ExpectedDifference, compare_results
from photontest.engine.rust import reference
from photontest.engine.run import run_backtest
from tests.engine_corpus import CORPUS, result_items


def trade(**changes):
    values = dict(symbol="AAA", side="long", entry_timestamp="2024-01-01",
                  exit_timestamp="2024-01-02", shares=1., entry_price=10.,
                  exit_price=11., exit_kind="market", direct_costs=0.,
                  slippage=0., pnl=1.)
    return {**values, **changes}


def result(trades=None):
    trades = [trade()] if trades is None else trades
    net = sum(t["pnl"] + t.get("funding_accrual", 0.) for t in trades)
    return dict(strategy_name="main", trades=trades, initial_capital=1000.,
                equity_curve=[1000., 1000. + net],
                equity_curve_alloc_net=[1000., 1000. + net],
                portfolio_equity_curve=[1000., 1000. + net],
                account_summary={"position_mark_value": 0.})


@pytest.fixture(scope="module")
def engine_runs():
    runs = []
    for _ in range(2):
        strategies, frame, options = CORPUS[0].build()
        options["bar_core"] = "off"  # Exercise the Python reference loop.
        runs.append(run_backtest(strategies, frame, CORPUS[0].initial_capital, options))
    return runs


def test_identical_engine_runs(engine_runs):
    report = compare_results(*engine_runs)
    assert report.passed, report.text()
    assert report.reference_events == report.candidate_events > 0
    assert report.first_difference is None
    assert report.accounting_errors == []


@pytest.mark.parametrize("field,value", [("shares", 999.), ("exit_price", 999.),
                                         ("exit_date", 99999)])
def test_changed_engine_trade_is_first_difference(engine_runs, field, value):
    source = engine_runs[0]
    candidate = deepcopy(source)
    item = next(r for r in result_items(candidate) if r["trades"])
    item["trades"][0][field] = value
    report = compare_results(source, candidate)
    assert not report.passed
    assert report.first_difference["candidate"][field] == value
    assert report.first_difference["strategy"] == item["strategy_name"]


def test_partial_exits_are_ordered_pieces():
    source = result([trade(shares=2., pnl=2.), trade(exit_timestamp="2024-01-03")])
    assert compare_results(source, deepcopy(source)).reference_events == 2
    candidate = deepcopy(source)
    candidate["trades"].reverse()
    assert not compare_results(source, candidate).passed
    candidate["trades"] = [trade(shares=3., pnl=3.)]
    report = compare_results(source, candidate)
    assert not report.passed
    assert (report.reference_events, report.candidate_events) == (2, 1)


@pytest.mark.parametrize("predicate", [False, True])
def test_expected_difference_is_field_scoped(predicate):
    source = result()
    candidate = deepcopy(source)
    candidate["trades"][0]["shares"] = 2.
    selector = {"predicate": lambda t: t["symbol"] == "AAA"} if predicate else {
        "strategy": "main", "symbol": "AAA", "entry_timestamp": "2024-01-01"}
    expected = [ExpectedDifference(candidate_values={"shares": 2.}, **selector)]
    report = compare_results(source, candidate, expected=expected)
    assert report.passed, report.text()
    candidate["trades"][0]["exit_price"] = 42.
    assert not compare_results(source, candidate, expected=expected).passed
    assert not compare_results(source, source, expected=expected).passed
    assert not compare_results(source, candidate, expected=[ExpectedDifference(
        strategy="missing", symbol="AAA", entry_timestamp="2024-01-01",
        candidate_values={"shares": 2.})]).passed


@pytest.mark.parametrize("matches,passed", [(100, True), (99, True), (98, False)])
def test_book_event_threshold(matches, passed):
    source = result([trade(entry_timestamp=i, exit_timestamp=i + 1) for i in range(100)])
    candidate = deepcopy(source)
    for t in candidate["trades"][matches:]:
        t["exit_timestamp"] += 1
    report = compare_results(source, candidate, kind="book")
    assert report.passed is passed, report.text()
    assert report.per_strategy["main"]["matched_pct"] == matches


def test_book_matches_exit_pieces_after_missing_piece():
    source = result([trade(exit_timestamp=i) for i in range(100)])
    candidate = result(source["trades"][1:])
    report = compare_results(source, candidate, kind="book")
    assert report.passed, report.text()
    assert report.matched_events == 99


@pytest.mark.parametrize("ratio,passed", [(1.01, True), (1.0101, False)])
def test_book_final_equity_threshold(ratio, passed):
    source = result()
    candidate = deepcopy(source)
    # Omit attribution: this fixture tests screening independently of accounting.
    candidate.pop("equity_curve_alloc_net")
    candidate["equity_curve"][-1] *= ratio
    candidate["portfolio_equity_curve"][-1] *= ratio
    assert compare_results(source, candidate, kind="book").passed is passed


def test_case_equity_and_accounting_checks():
    source = result()
    candidate = deepcopy(source)
    candidate["equity_curve"][0] += .1
    report = compare_results(source, candidate)
    assert not report.passed
    assert report.equity["main"]["max_relative_difference"] > 0
    candidate = deepcopy(source)
    candidate["equity_curve_alloc_net"][-1] += 2.
    report = compare_results(candidate, candidate)
    assert not report.passed
    assert report.accounting_errors
    candidate = deepcopy(source)
    candidate["trades"][0]["pnl"] = 5.
    assert not compare_results(candidate, candidate).passed


def test_accounting_uses_net_and_excludes_trackers():
    main = result([trade(funding_accrual=2., dividends=1., pnl=2.)])
    main["equity_curve"] = [1000., 1100.]  # Gross headline is not net attribution.
    tracker = {**result(), "strategy_name": "tracker", "is_tracker": True}
    portfolio = {"strategy_name": "PORTFOLIO", "equity_curve": [1000., 1004.],
                 "initial_capital": 1000., "trades": []}
    assert compare_results([main, tracker, portfolio], [main, tracker, portfolio]).passed


def test_nonfinite_required_value_does_not_pass():
    source = result([trade(pnl=float("nan"))])
    assert not compare_results(source, source).passed


def test_solo_account_interest_remainder_must_close_every_row():
    source = result([])
    source.update(equity_curve=[1000., 1002.], portfolio_equity_curve=[1000., 1002.],
                  account_interest_curve=[0., 2.])
    assert compare_results(source, source).passed
    for remainder in ([0., 1.], [0.]):
        candidate = {**source, "account_interest_curve": remainder}
        assert not compare_results(source, candidate).passed


def test_strategy_owned_interest_is_separate_from_trade_pnl_and_funding():
    source = result([])
    source.update(equity_curve=[1000., 999.], portfolio_equity_curve=[1000., 999.],
                  equity_curve_alloc_net=[1000., 999.], interest_cash_flow=-1.)
    assert compare_results(source, source).passed
    assert not compare_results(source, {**source, "interest_cash_flow": 0.}).passed


def test_float_relative_and_absolute_floor():
    source = result()
    candidate = deepcopy(source)
    candidate["trades"][0]["slippage"] = 1e-10
    candidate["trades"][0]["shares"] += 5e-7
    assert compare_results(source, candidate).passed
    assert not compare_results(source, candidate, float_rel=1e-8).passed


def test_exact_mode_needs_equal_numbers(monkeypatch):
    source = result()
    with_nan = deepcopy(source)
    with_nan["trades"][0]["slippage"] = float("nan")
    assert compare_results(with_nan, deepcopy(with_nan), exact=True).passed  # NaN equals NaN
    assert compare_results(source, deepcopy(source), exact=True).passed
    one_ulp = deepcopy(source)
    one_ulp["trades"][0]["exit_price"] = math.nextafter(11., math.inf)
    assert compare_results(source, one_ulp, exact=False).passed
    report = compare_results(source, one_ulp, exact=True)
    assert not report.passed and report.first_difference["fields"] == ["exit_price"]
    curve = deepcopy(source)
    curve["equity_curve"][-1] = math.nextafter(curve["equity_curve"][-1], 0.)
    assert not compare_results(source, curve, exact=True).passed
    rounded_sum = deepcopy(source)  # The candidate's own PnL identity keeps the tolerance.
    rounded_sum["trades"][0]["pnl"] = 1. + 1e-13
    assert compare_results(rounded_sum, deepcopy(rounded_sum), exact=True).passed
    monkeypatch.setenv("PHOTON_RUST_COMPARE_EXACT", "1")
    assert not compare_results(source, one_ulp).passed
    assert compare_results(source, one_ulp, exact=False).passed


def test_reference_cache_key_reuse_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "CACHE_ROOT", tmp_path)
    calls = []
    def run():
        calls.append(1)
        return {"value": len(calls)}
    assert reference.cached_python_run({"a": 1, "b": 2}, run) == {"value": 1}
    assert reference.cached_python_run({"b": 2, "a": 1}, run) == {"value": 1}
    assert len(calls) == 1
    assert reference.cached_python_run({"a": 2}, run) == {"value": 2}
    assert len(list(tmp_path.glob("*.pkl"))) == 2
    for path in tmp_path.glob("*.pkl"):
        path.write_bytes(b"not a pickle")
    assert reference.cached_python_run({"a": 1, "b": 2}, run) == {"value": 3}
    assert len(reference.engine_source_digest()) == 64


def test_exit_timestamps_compare_exactly_even_at_large_bar_indices():
    source = result([trade(exit_timestamp=1_000_000)])
    candidate = deepcopy(source)
    candidate["trades"][0]["exit_timestamp"] += 1
    assert not compare_results(source, candidate).passed


def test_expected_exit_timestamp_passes_book_screening():
    source = result()
    candidate = deepcopy(source)
    candidate["trades"][0]["exit_timestamp"] = "2024-01-03"
    report = compare_results(source, candidate, kind="book", expected=[ExpectedDifference(
        strategy="main", symbol="AAA", entry_timestamp="2024-01-01",
        candidate_values={"exit_timestamp": "2024-01-03"})])
    assert report.passed, report.text()


def test_single_partial_allocation_does_not_claim_full_account_coverage():
    source = result()
    source["equity_curve_role"] = "strategy_attribution"
    source["portfolio_equity_curve"] = [2000., 2001.]
    source.pop("account_summary")
    report = compare_results(source, source)
    assert report.passed, report.text()
    assert report.accounting_skipped


def test_open_positions_skip_closed_trade_identity():
    source = result()
    source["trades"] = []
    source["account_summary"]["position_mark_value"] = 10.
    report = compare_results(source, source)
    assert report.passed, report.text()
    assert any("open positions" in reason for reason in report.accounting_skipped)


def test_reference_source_digest_tracks_package_sources_only(tmp_path, monkeypatch):
    package = tmp_path / "photontest"
    (package / "engine" / "rust").mkdir(parents=True)
    source = package / "engine" / "run.py"
    source.write_text("first")
    rust = package / "engine" / "rust" / "compare.py"
    rust.write_text("comparison v1")
    with monkeypatch.context() as patch:
        patch.setattr(reference, "_PACKAGE_ROOT", package)
        patch.setattr(reference, "CACHE_ROOT", tmp_path / "cache")
        reference.engine_source_digest.cache_clear()
        try:
            first = reference.engine_source_digest()
            rust.write_text("comparison v2")
            reference.engine_source_digest.cache_clear()
            assert reference.engine_source_digest() == first
            assert reference.cached_python_run({}, lambda: 1) == 1
            source.write_text("second")
            assert reference.engine_source_digest() == first  # Memoized in process.
            reference.engine_source_digest.cache_clear()
            second = reference.engine_source_digest()
            assert second != first
            assert reference.cached_python_run({}, lambda: 2) == 2
            source.rename(source.with_name("other.py"))
            reference.engine_source_digest.cache_clear()
            assert reference.engine_source_digest() != second
        finally:
            reference.engine_source_digest.cache_clear()


def test_offsetting_open_positions_do_not_look_flat():
    source = result()
    source["trades"] = []
    # A zero net mark can contain offsetting long and short holdings.
    source["gross_exposure_frac"] = [0., 1.]
    report = compare_results(source, source)
    assert report.passed, report.text()
    assert any("open positions" in reason for reason in report.accounting_skipped)


def test_accounting_includes_reported_unattributed_funding_cash_flow():
    source = result()
    for field in ("equity_curve", "equity_curve_alloc_net", "portfolio_equity_curve"):
        source[field][-1] -= .25
    source["funding_cash_flow"] = -.25
    assert compare_results(source, source).passed
    candidate = deepcopy(source)
    candidate["funding_cash_flow"] = -.5
    assert not compare_results(source, candidate).passed
    candidate.pop("funding_cash_flow")
    assert not compare_results(source, candidate).passed


def test_opposing_interest_and_roll_errors_do_not_cancel_in_strict_comparison():
    source = result([])
    source.update(interest_cash_flow=-1., roll_cash_flow=1.)
    candidate = {**source, "interest_cash_flow": -2., "roll_cash_flow": 2.}

    report = compare_results(source, candidate)

    assert not report.passed, report.text()


@pytest.mark.parametrize("field", [
    "interest_cash_flow", "roll_cash_flow", "funding_cash_flow",
])
def test_carry_scalar_comparison_checks_field_presence(field):
    source = result([])
    source[field] = 0.
    candidate = {key: value for key, value in source.items() if key != field}

    assert not compare_results(source, candidate).passed


def test_multirow_account_interest_curve_is_compared_directly():
    source = {"strategy_name": "PORTFOLIO", "trades": [],
              "equity_curve": [1000., 1000.], "account_interest_curve": [0., 0.]}
    tracker = {**result([]), "strategy_name": "tracker", "is_tracker": True}
    candidate = [{**source, "account_interest_curve": [0., 1.]}, tracker]

    assert not compare_results([source, tracker], candidate).passed


def test_multirow_account_interest_curve_comparison_checks_field_presence():
    source = {"strategy_name": "PORTFOLIO", "trades": [],
              "equity_curve": [1000., 1000.], "account_interest_curve": [0., 0.]}
    tracker = {**result([]), "strategy_name": "tracker", "is_tracker": True}
    candidate = [{key: value for key, value in source.items()
                  if key != "account_interest_curve"}, tracker]

    assert not compare_results([source, tracker], candidate).passed


def test_carry_fields_use_existing_float_tolerance():
    source = {"strategy_name": "PORTFOLIO", "trades": [],
              "equity_curve": [1000., 1000.], "interest_cash_flow": 1000.,
              "account_interest_curve": [1000., 1000.]}
    tracker = {**result([]), "strategy_name": "tracker", "is_tracker": True}
    candidate_row = {**source, "interest_cash_flow": 1000.0005,
                     "account_interest_curve": [1000., 1000.0005]}

    assert compare_results([source, tracker], [candidate_row, tracker]).passed
    candidate_row["account_interest_curve"][-1] = 1000.002
    assert not compare_results([source, tracker], [candidate_row, tracker]).passed
