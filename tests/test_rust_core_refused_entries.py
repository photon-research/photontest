"""R27: refused-entry records on the Rust core, strictly against Python (the reference).

With ``include_refused_entries=True`` the Rust core reports the refusals Python's engine reports (kernel _refuse,
results._compact_refused_entries): the same rows, reasons, owners and dates in the same order, and the trades,
equity and warnings stay those of Python. Before R27 every such run fell back to Python.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

SELECTORS = {"realtest": dict(selector_mode="realtest", allocator_mode="realtest"),
             "sequential": dict(selector_mode="sequential", allocator_mode="sequential")}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=100_000.):
    options = {**options, "include_refused_entries": True}
    reference = _rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    assert [row.get("refused_entries") for row in candidate] == [row.get("refused_entries") for row in reference]
    return reference[-1]["refused_entries"]


def _frame(seed, n_sym=4, bars=40, hourly=False, zero_volume=0.0, nan_scores=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=bars)
    frames = []
    for k in range(n_sym):
        close = (40 + 15 * k) * np.exp(np.cumsum(rng.normal(0, .02, bars)))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, .008, bars))
        spread = np.abs(rng.normal(0, .01, bars))
        volume = np.full(bars, 1e5)
        volume[rng.random(bars) < zero_volume] = 0.0
        score = rng.normal(0, 1, bars)
        score[rng.random(bars) < nan_scores] = np.nan
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * (1 + spread),
                                    "L": np.minimum(open_, close) * (1 - spread), "C": close, "V": volume,
                                    "X_SCORE": score, "X_CAT": float(k % 2 + 1)},
                                   index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    if hourly:  # seven hourly bars a day, labelled at their end
        stamps = frame.index.get_level_values(0).unique().sort_values()
        days = pd.bdate_range(stamps[0], periods=len(stamps) // 7 + 1)
        frame = frame.rename(index={d: days[i // 7] + pd.Timedelta(hours=10 + i % 7) for i, d in enumerate(stamps)},
                             level=0)
        frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _options(selector, timeframe, **extra):
    options = dict(timeframe=timeframe, liquidate_on_end=True, fee_model="commission", commission_fixed=1.0,
                   **SELECTORS[selector])
    if timeframe == "1h":
        options.update(bar_label="end", time_index_guard="off")
    options.update(extra)
    return options


def _reasons(rows):
    return {row["cap_name"] for row in rows if "cap_name" in row}


SLOT_REASONS = {"max_positions", "max_same_symbol", "opposite_held", "max_same_category", "entry_skip_at_fill",
                "zero_volume"}


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("selector", sorted(SELECTORS))
def test_slots_sizing_cash_volume_and_skips(selector, timeframe):
    # Shared slots (MaxPositions, a symbol another strategy takes, the opposite side held, a category cap), a
    # non-finite SetupScore, EntrySkip at the fill, a zero-volume bar and (RealTest) a share order sized to zero cash.
    frame = _frame(1, hourly=timeframe == "1h", zero_volume=.08, nan_scores=.15)
    specs = [dict(name="a", side="long", entry_setup="C > C[1]", setup_score="X_SCORE", exit_rule="BarsHeld >= 2",
                  qty_type="percent", quantity=.3, max_positions=2, category="X_CAT", max_same_cat=1,
                  entry_skip="O > C[1] * 1.006"),
             dict(name="b", side="short", entry_setup="C < C[1]", setup_score="-ROC(C, 2)", exit_rule="BarsHeld >= 3",
                  qty_type="percent", quantity=.2, max_positions=2)]
    if selector == "realtest":
        # (the sequential selector with this long share strategy beside the short one differs from Python already
        # with the option off: a separate, pre-existing gap)
        specs.append(dict(name="c", side="long", entry_setup="ROC(C, 2) > 0", setup_score="C", exit_rule="BarsHeld >= 2",
                          qty_type="shares", quantity=3000., max_positions=3, entry_time="this_close"))
    build = lambda: [AdvancedStrategy(**spec) for spec in specs]
    rows = _strict(build, frame, _options(selector, timeframe, allow_negative_free_cash=False,
                                          allow_multi_strategy_same_symbol=False, rt_skip_zero_volume_fills=True))
    expected = SLOT_REASONS | {"zero_sizing"} if selector == "realtest" else SLOT_REASONS - {"max_same_symbol"} | {"setup_skip"}
    assert expected <= _reasons(rows), _reasons(rows)


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("turns", ["default", "turns"])
def test_realtest_turns_setups_skips_and_working_orders(turns, timeframe):
    # MaxPerTurn (reported after the turn's entries without Turns), MaxSetups, SetupSkip, short-lived limit orders
    # (EntryOrderDays 1) and a stop order at a negative level (an order [PY] sizes to zero).
    frame = _frame(2, n_sym=5, hourly=timeframe == "1h")
    build = lambda: [
        AdvancedStrategy(name="a", side="long", entry_setup="C > MA(C, 3)", setup_score="ROC(C, 3)",
                         exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.15, max_positions=4,
                         max_per_turn=1, setup_skip="C < C[2]"),
        AdvancedStrategy(name="b", side="long", entry_setup="ROC(C, 1) > 0", setup_score="-C",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=.1, max_positions=4,
                         max_setups=1, entry_limit="C * 0.995"),
        AdvancedStrategy(name="c", side="short", entry_setup="C < MA(C, 4)", setup_score="X_SCORE",
                         exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.1, max_positions=3,
                         max_per_turn=2, entry_stop="if(C > 60, L * 0.995, 0 - 1)")]
    rows = _strict(build, frame, _options("realtest", timeframe, rt_selection_mode=turns, entry_order_days=1,
                                          allow_multi_strategy_same_symbol=True, allow_opposite_same_sym=True))
    expected = {"max_setups", "setup_skip", "zero_sizing"}
    if turns == "default":
        expected.add("max_per_turn")
    assert expected <= _reasons(rows), _reasons(rows)


CAPS = {
    "account": dict(exposure_mode="weight", max_gross_exposure=.7, max_long_net_exposure=.5,
                    max_short_net_exposure=.3, max_symbol_exposure=.25),
    "group_counts": dict(rt_group_caps=True, stats_groups=[{"name": "grp", "strategies": ["a", "b"],
                                                            "max_positions": 3, "max_same_symbol": 1}]),
    "group_money": dict(rt_group_caps=True, stats_groups=[{"name": "grp", "strategies": ["a", "b"],
                                                           "max_gross_exposure": .6, "max_net_exposure": .3,
                                                           "min_net_exposure": -.2, "max_symbol_exposure": .2}]),
    "group_new": dict(rt_group_caps=True, stats_groups=[{"name": "grp", "strategies": ["a", "b"],
                                                         "max_new_positions": 1}]),
    "leverage": dict(enable_leverage=True, max_leverage=1.2, exposure_mode="weight", max_gross_exposure=1.5),
}
CAP_REASONS = {"account": {"max_gross_exposure", "max_long_exposure", "max_symbol_exposure"},
               "group_counts": {"max_positions", "max_same_symbol"},
               "group_money": {"max_gross_exposure", "max_symbol_exposure"},
               "group_new": {"max_new_positions"},
               "leverage": {"qty_zero_after_sizing"}}


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("caps", sorted(CAPS))
def test_realtest_account_group_symbol_and_leverage_caps(caps, timeframe):
    frame = _frame(3, n_sym=5, hourly=timeframe == "1h")
    build = lambda: [
        AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="ROC(C, 2)",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=.25, max_positions=4),
        AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", setup_score="-ROC(C, 2)",
                         exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.2, max_positions=3),
        AdvancedStrategy(name="c", side="long", entry_setup="C > MA(C, 4)", setup_score="C",
                         exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.4, max_positions=2,
                         entry_time="this_close")]
    rows = _strict(build, frame, _options("realtest", timeframe, allow_opposite_same_sym=True,
                                          allow_multi_strategy_same_symbol=True, **CAPS[caps]))
    owners = {(row["cap_name"], row["cap_owner_type"]) for row in rows if "cap_name" in row}
    assert CAP_REASONS[caps] <= _reasons(rows), owners
    if caps.startswith("group"):
        assert any(owner == "stats_group" for _, owner in owners), owners


def test_realtest_stats_group_max_entries_reports_the_group():
    frame = _frame(4, n_sym=4)
    build = lambda: [
        AdvancedStrategy(name=name, side="long", entry_setup="C > C[1]", setup_score=score, exit_rule="BarsHeld >= 2",
                         qty_type="percent", quantity=.1, max_positions=3)
        for name, score in (("a", "ROC(C, 2)"), ("b", "C"))]
    rows = _strict(build, frame, _options("realtest", "1d", rt_group_caps=True, allow_multi_strategy_same_symbol=True,
                                          stats_groups=[{"name": "grp", "strategies": ["a", "b"],
                                                         "max_entries": "Max(0, 2 - PosCount)"}]))
    assert any(row.get("cap_name") == "max_entries" and row["cap_owner"] == "grp" for row in rows), rows


@pytest.mark.parametrize("seed", [3, 12, 16, 21, 39])
@pytest.mark.parametrize("selector", sorted(SELECTORS))
def test_random_books(seed, selector):
    # A few generated books (the R27 sweep's generator): mixed entry kinds, caps, groups, gaps and zero volume.
    from tests.rust_core_refusal_books import book

    build, frame, options = book(seed, selector)
    _strict(build, frame, options)


@pytest.mark.parametrize("selector", sorted(SELECTORS))
def test_analysis_window_keeps_only_its_refusals(selector):
    # The rows before analysis_start are dropped as Python drops them (run.py _attach_timeframe_result_contract).
    frame = _frame(6)
    build = lambda: [AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C",
                                      exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.3, max_positions=1)]
    rows = _strict(build, frame, _options(selector, "1d", analysis_start="2023-01-20"))
    assert rows and all(row["date"] >= "2023-01-20" for row in rows)


@pytest.mark.parametrize("refused", [False, True])
def test_sequential_zero_size_cell_takes_its_slot(refused):
    # [PY] allocator.try_schedule schedules the best cell before sizing it at the fill: A (the best score) sizes to
    # zero shares there (qty_zero_after_sizing) but took the strategy's only slot, so B is refused (max_positions)
    # and nothing trades. The core used to free the slot and buy B (found by the R27 sweep; a decision fix).
    dates = pd.bdate_range("2024-01-02", periods=6)
    frame = pd.concat([pd.DataFrame(dict(O=px, H=px * 1.01, L=px * .99, C=px, V=1e5, X_SCORE=score),
                                    index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
                       for symbol, px, score in (("A", 400., 2.), ("B", 20., 1.))]).sort_index()
    build = lambda: [AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1", setup_score="X_SCORE",
                                      exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.003, max_positions=1,
                                      qty_round=1)]
    options = _options("sequential", "1d")
    if refused:
        rows = _strict(build, frame, options)
        assert [(row["symbol"], row["cap_name"]) for row in rows] == [("B", "max_positions"),
                                                                      ("A", "qty_zero_after_sizing")]
    else:
        reference = run_backtest(build(), frame, 100_000., {**options, "core": "python"})
        candidate = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
        assert candidate["core_path"] == "rust"
        assert compare_results(reference, candidate, kind="case").passed
        assert candidate["trades"] == reference["trades"] == []


def test_report_is_deduplicated_and_capped_like_python(monkeypatch):
    # The core keeps the first row per date, strategy and symbol and at most REFUSED_ENTRIES_MAX_ROWS, then the
    # truncation marker counts the rest (results._compact_refused_entries), so huge runs stay small.
    import photontest.engine.results as results

    monkeypatch.setattr(results, "REFUSED_ENTRIES_MAX_ROWS", 7)
    frame = _frame(7)
    build = lambda: [AdvancedStrategy(name=name, side="long", entry_setup="C > 0", setup_score=score,
                                      exit_rule="BarsHeld >= 3", qty_type="percent", quantity=.2, max_positions=1)
                     for name, score in (("a", "C"), ("b", "-C"))]
    rows = _strict(build, frame, _options("realtest", "1d"))
    assert len(rows) == 8 and rows[-1]["truncated"] > 0 and rows[-1]["reason"].startswith("truncated: ")


@pytest.mark.parametrize("refused", [False, True])
def test_sequential_selector_sizes_at_the_fill_and_reads_held_opposites(refused):
    # [PY] _fill_scheduled_py sizes a sequential order at its fill: a long clipped to the cash sees the short proceeds
    # of the bar's earlier fills (the core clipped it at the allocation, before them); and try_schedule's opposite
    # check reads the positions held at the pass start, not this pass's orders (the core read both). Both differed
    # with the option off (R27 follow-up).
    frame = _frame(1)
    build = lambda: [
        AdvancedStrategy(name="b", side="short", entry_setup="C < C[1]", setup_score="-ROC(C, 2)",
                         exit_rule="BarsHeld >= 3", qty_type="percent", quantity=.2, max_positions=2),
        AdvancedStrategy(name="c", side="long", entry_setup="ROC(C, 2) > 0", setup_score="C",
                         exit_rule="BarsHeld >= 2", qty_type="shares", quantity=900., max_positions=3,
                         entry_time="this_close")]
    options = _options("sequential", "1d")
    if refused:
        _strict(build, frame, options)
    else:
        reference = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "python"}))
        candidate = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
        assert candidate[-1]["core_path"] == "rust"
        report = compare_results(reference, candidate, kind="case")
        assert report.passed, report.text()


@pytest.mark.parametrize("seed, selector", [(0, "sequential"), (11, "sequential"), (59, "sequential"),
                                            (4, "realtest"), (105, "realtest"), (191, "realtest"),
                                            (27, "realtest"), (58, "realtest")])
def test_generated_books_that_differed(seed, selector):
    # Sequential: sizing at the fill and held opposites (above). RealTest (4, 105, 191): queued ThisClose orders hold
    # no MaxSetups slot in a later pass ([PY] kernel W.slots counts resting orders only). 27, 58: a candidate on a
    # missing bar keeps its MaxSetups slot, so a later candidate reports max_setups (trades were already equal).
    from tests.rust_core_refusal_books import book

    build, frame, options = book(seed, selector)
    _strict(build, frame, options)


@pytest.mark.parametrize("refused", [False, True])
def test_a_setup_on_a_missing_bar_keeps_its_max_setups_slot(refused):
    # [PY] kernel _cand_push: a shifted setup is a candidate on the next grid row although its symbol (A) has no bar
    # there; a count cap (the group's MaxSameSym: Holder holds A) refuses it after it took Picker's only MaxSetups
    # slot, so B is refused too (max_setups). The core had no such candidate and bought B on that row (decision fix).
    dates = pd.bdate_range("2024-01-02", periods=10)
    frame = pd.concat([pd.DataFrame(dict(O=np.r_[px, px * (1 + .01 * np.arange(9))], C=px * (1 + .01 * np.arange(10)),
                                         V=1e5), index=pd.MultiIndex.from_product([dates, [symbol]],
                                                                                   names=["date", "symbol"]))
                       for symbol, px in (("A", 50.), ("B", 20.))]).sort_index()
    frame["H"], frame["L"] = frame[["O", "C"]].max(axis=1) * 1.01, frame[["O", "C"]].min(axis=1) * .99
    frame = frame.drop(index=(dates[5], "A"))
    build = lambda: [
        AdvancedStrategy(name="Holder", side="long", entry_setup="BarNum == 1", exit_rule="0", qty_type="shares",
                         quantity=1., symbols=["A"]),
        AdvancedStrategy(name="Picker", side="long", entry_setup="C > 0", setup_score="C", exit_rule="BarsHeld >= 1",
                         qty_type="shares", quantity=1., max_setups=1, max_positions=5)]
    options = _options("realtest", "1d", allow_multi_strategy_same_symbol=True, rt_group_caps=True,
                       stats_groups=[{"name": "G", "strategies": ["Holder", "Picker"], "max_same_symbol": 1}])
    if refused:
        rows = _strict(build, frame, options)
        assert ("Picker", "B", "max_setups") in {(r["strategy"], r["symbol"], r["cap_name"]) for r in rows
                                                 if r.get("date", "").startswith(str(dates[5].date()))}
    else:
        reference = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "python"}))
        candidate = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
        assert candidate[-1]["core_path"] == "rust"
        report = compare_results(reference, candidate, kind="case")
        assert report.passed, report.text()


def test_allow_missing_bar_setup_has_no_candidate_on_the_missing_row():
    # AllowMissingBar carries the setup to the symbol's next bar: [PY] has no candidate (no invalid_price row) on the
    # missing row, also after the symbol's last bar (crypto book LUNAUSDT).
    frame = _frame(8, n_sym=3)
    keep = ~((frame.index.get_level_values(1) == "S1")
             & frame.index.get_level_values(0).isin(pd.bdate_range("2023-01-12", periods=3)))
    keep &= ~((frame.index.get_level_values(1) == "S2") & (frame.index.get_level_values(0) > pd.Timestamp("2023-02-10")))
    frame = frame[keep]
    build = lambda: [AdvancedStrategy(name=name, side="long", entry_setup="C < C[1]", setup_score="C",
                                      exit_rule="BarsHeld >= 1", qty_type="percent", quantity=.1, max_positions=3,
                                      allow_missing_bar=carry)
                     for name, carry in (("carry", True), ("plain", None))]
    rows = _strict(build, frame, _options("realtest", "1d", allow_multi_strategy_same_symbol=True))
    invalid = {(row["strategy"], row["symbol"]) for row in rows if row.get("cap_name") == "invalid_price"}
    assert ("plain", "S2") in invalid and not any(name == "carry" for name, _ in invalid), invalid


def test_refused_entries_cost_nothing_when_off():
    # The option off: no records and the very same results as before (the records are output only).
    frame = _frame(5)
    build = lambda: [AdvancedStrategy(name="a", side="long", entry_setup="C > C[1]", setup_score="C",
                                      exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.4, max_positions=1)]
    options = _options("realtest", "1d")
    off = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    on = run_backtest(build(), frame, 100_000., {**options, "core": "rust", "include_refused_entries": True})
    assert off["core_path"] == on["core_path"] == "rust"
    assert "refused_entries" not in off and on["refused_entries"]
    assert off["trades"] == on["trades"] and off["equity_curve"] == on["equity_curve"]


def test_alone_and_missed_portfolio_job_runs_on_rust(tmp_path, monkeypatch):
    # PhotonDesk "Alone and missed": the portfolio job always asks for refused entries (rts_variants.py run_variant);
    # it now runs on Rust with Python's records.
    from photontest.rts_variants import prepare_alone, run_variant

    monkeypatch.setenv("PHOTONTEST_TRIAL_REGISTRY_PATH", str(tmp_path / "trials.db"))
    bars = ["Date,Symbol,Open,High,Low,Close,Volume"]
    for day, (a, b) in enumerate(zip([100, 102, 104, 103, 106, 108, 107], [50, 51, 50, 52, 53, 52, 54])):
        date = f"2025-01-{6 + day:02d}"
        bars += [f"{date},AAA,{a},{a + 2},{a - 1},{a + 1},10000", f"{date},BBB,{b},{b + 1},{b - 1},{b + .5},10000"]
    (tmp_path / "bars.csv").write_text("\n".join(bars) + "\n")
    strategy = ("Strategy: {name}\n    Side: Long\n    Quantity: 10\n    QtyType: Shares\n"
                "    EntrySetup: BarNum = 1 or BarNum = 4\n    ExitRule: BarsHeld >= 2\n")
    path = tmp_path / "case.rts"
    path.write_text("Settings:\n    StartDate: 2025-01-06\n    EndDate: Latest\n"
                    + "".join(strategy.format(name=name) for name in ("Hold", "Second", "Third"))
                    + "Combined:\n    MaxSameSym: 1\nStatsGroup: Pair\n    Using: Second, Third\n    MaxSameSym: 1\n")
    data = str(tmp_path / "bars.csv")
    jobs = {core: next(job for job in prepare_alone(path, data=data, engine_options={"core": core})["jobs"]
                       if job["unit"]["kind"] == "portfolio") for core in ("python", "rust")}
    reference, candidate = run_variant(jobs["python"]), run_variant(jobs["rust"])
    assert reference["status"] == candidate["status"] == "completed", (reference, candidate)
    assert candidate["core_path"] == "rust", candidate.get("core_fallback")
    assert candidate["refused_entries"] and candidate["refused_entries"] == reference["refused_entries"]
    assert candidate["trades"] == reference["trades"]
