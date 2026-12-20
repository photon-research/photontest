"""Expose Python's recorded carry to strict Rust comparisons, only during tests.

The Python result builder does not publish the native core's carry fields. This
fixture observes its existing ledger and diagnostic hooks; it never derives a
reference component from candidate results or from an equity residual.
"""
import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust.compare import ExpectedDifference
from photontest.target_planning import compensated_sum

INTEREST = {"cash_interest_credit", "margin_interest_debit", "short_borrow_debit",
            "short_proceeds_interest_credit"}


def _attach(results, source):
    rows = results if isinstance(results, list) else [results]
    portfolio = source["portfolio"]
    strategies = portfolio.strategies
    count = len(strategies)
    totals = {key: np.zeros(count + 1) for key in ("interest_cash_flow", "roll_cash_flow", "funding_cash_flow")}
    account_curve = np.zeros(len(source["state"].equity_curves))
    # The engine posts carry to cash once per bar and owner, as one sum: an account (or separate strategy cash)
    # interest transition by its compensated cash_delta, a strategy's funding or position financing by a plain sum
    # over its symbols (driver.py _balance_account, _fund_si, _int_si). The totals add those posted sums bar by
    # bar, in the engine's order, not the events one by one.
    groups = []
    for event in source["_account_events"]:
        component = event.component
        key = ("interest_cash_flow" if component in INTEREST else
               "roll_cash_flow" if component == "roll_cost" else
               "funding_cash_flow" if component == "funding" else None)
        if key is None:
            continue
        parts = event.transition_id.split(":")
        owner = count if parts[5] == "portfolio" else int(parts[6])
        # roll costs stay one event per group (each is its own cash posting)
        group = (int(parts[1]), key, owner, parts[7] == "symbol") if key != "roll_cash_flow" else None
        if group is not None and groups and groups[-1][0] == group:
            groups[-1][1].append(event.cash_delta)
        else:
            groups.append((group or (int(parts[1]), key, owner, True), [event.cash_delta]))
    for (bar, key, owner, position), deltas in groups:
        if position:  # a plain left-to-right sum, as the engine's += loop (Python's sum() of floats compensates)
            posted = 0.0
            for delta in deltas:
                posted += delta
        else:
            posted = compensated_sum(deltas)
        totals[key][owner] += posted
        if owner == count and key == "interest_cash_flow":
            account_curve[bar] += posted
    enabled = {
        "interest_cash_flow": source["balance_interest_policy"] is not None or source["financing_interest_policy"] is not None,
        "funding_cash_flow": source["accrue_funding"],
        "roll_cash_flow": source["roll_cost_policy"] == "apply",
    }
    # Trackers deliberately have no account-ledger events. Their recorded carry
    # is usable directly when only one non-dividend position component is active.
    tracker_components = [key for key, active in enabled.items() if active and (
        key != "interest_cash_flow" or source["financing_interest_policy"] is not None)]
    for si, strategy in enumerate(strategies):
        if not tracker_components or not strategy.is_tracker:
            continue
        if len(tracker_components) != 1 or source["has_owner_fees"]:
            raise AssertionError("Python tracker reference capture needs separately recorded carry components")
        dividends = sum(trade.get("dividends", 0.) for trade in source["state"].trades[si])
        dividends += float(source["dividend_accrued_open"][si].sum()) if source["has_dividends"] else 0.
        totals[tracker_components[0]][si] = source["tracker_analytic_carry"][si] - dividends
    names = {strategy.name: si for si, strategy in enumerate(strategies)}
    for row in rows:
        if not source["reference_audit_requested"] and "account_summary" in row:
            # Auxiliary recording must not turn an unaudited test input into
            # an authored ledger-hash expectation for the candidate.
            row["account_summary"]["ledger_evidence_hash"] = None
        name = row["strategy_name"]
        for key, active in enabled.items():
            if not active:
                continue
            values = totals[key]
            if name in names:
                value = values[names[name]]
            elif name == "PORTFOLIO":
                # Python floats, so sum() adds them compensated as the glue does (numpy floats add plainly)
                value = float(values[count]) + sum(float(values[si]) for si, st in enumerate(strategies)
                                                   if not st.is_tracker)
            else:
                value = values[count]
            row[key] = float(value)
        if source["balance_interest_policy"] is not None and source["shared_cash"]:
            start = int(row.get("source_bar_offset", 0))
            row["account_interest_curve"] = np.cumsum(account_curve)[start:].tolist()
    return results


@pytest.fixture(autouse=True)
def python_carry_reference(monkeypatch):
    import photontest.engine.run as module

    original_simulate, original_run = module.run_simulation, module._run_backtest_scheduled
    captures = []

    def simulate(*args, **kwargs):
        options = dict(kwargs.get("options") or {})
        source = {"reference_audit_requested": bool(options.get("account_ledger_audit"))}
        previous = options.get("_setup_locals_sink")

        def setup(values):
            source.update(values)
            if previous is not None:
                previous(values)

        # Test-only recording changes no financial rule. Capturing every Python
        # run in these comparison modules also covers imported roll contracts.
        options.update(account_ledger_audit=True, _setup_locals_sink=setup)
        state = original_simulate(*args, **{**kwargs, "options": options})
        captures.append(source)
        return state

    def run(*args, **kwargs):
        start = len(captures)
        results = original_run(*args, **kwargs)
        sources = captures[start:]
        del captures[start:]
        assert len(sources) <= 1, "reference capture expects one Python simulation"
        return _attach(results, sources[0]) if sources else results

    monkeypatch.setattr(module, "run_simulation", simulate)
    monkeypatch.setattr(module, "_run_backtest_scheduled", run)


def _naive(dates) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(dates)
    return dates.tz_convert("UTC").tz_localize(None) if dates.tz is not None else dates


def _own_session_windows(options) -> dict[str, list[tuple[int, int]]]:
    """Each symbol-qualified Session window of the run (``"S00 08:00 - 09:30"``), in minutes after midnight."""
    from photontest.realtest_source_models import parse_named_session

    windows: dict[str, list[tuple[int, int]]] = {}
    for raw in ((options or {}).get("sessions") or {}).values():
        for window in parse_named_session(raw):
            if window.symbol:
                windows.setdefault(window.symbol, []).append((window.start_minute, window.end_minute))
    return windows


def daily_last_row_bars_held(reference, candidate, frame, options=None) -> list[ExpectedDifference]:
    """The one Rust-only difference a Rust-versus-Python compare allows for KNOWN_BUGS Daily-Intraday-1 case 1.

    A Daily-clock trade over intraday bars whose exit fills on its symbol's last row of a day: Rust counts the
    closes held before that row, [PY] counts the row's own close too, so the trade's ``bars_held`` is exactly 1
    lower on Rust (RUST_CORE_SEMANTICS 4.3 "Read during a row, cases 1, 3 and 5"). Each such trade gets one
    expectation naming its piece and the value Rust must report; every other field, the curves and the
    accounting still compare strictly, and a trade outside the condition stays a strict difference.
    ``reference`` is the Python result (its temporal contract names the Daily strategies and its session labels
    the days), ``frame`` the bars both ran on; a Daily-only symbol (``options["tf_data"]["1d"]``) has its day's bar
    on the day's last grid row (inside its own Session window when it has one), and a symbol with its own Session
    window (``"S00 08:00 - 09:30"``, UTC) ends its day at its last bar inside that window. The exit row must also be the day's Daily decision row, its last grid
    row of any symbol (inside that symbol's own window): an exit before the day decides holds no close of that day
    on either core, so a Rust Bars one lower there is a real difference and stays strict (Codex fix check P2).
    """
    ref_rows = reference if isinstance(reference, list) else [reference]
    cand_rows = candidate if isinstance(candidate, list) else [candidate]
    contract = ref_rows[0].get("temporal_contract") or {}
    daily = {name for name, clock in (contract.get("strategy_clocks") or {}).items() if clock.get("bar_size") == "1d"}
    if not contract.get("is_intraday") or not daily:
        return []
    labels = np.asarray(ref_rows[0]["session_labels"])
    grid = _naive(ref_rows[0]["bar_dates"])
    stamps = _naive(frame.index.get_level_values(0))
    rows = grid.get_indexer(stamps)
    windows = _own_session_windows(options)
    if windows:  # a bar's end in minutes after midnight (UTC sessions)
        label_end = ((options or {}).get("bar_label") or frame.attrs.get("bar_label") or "end") == "end"
        span = pd.Timedelta(0 if label_end else (options or {}).get("timeframe") or frame.attrs["timeframe"])
        ends = stamps + span
        minutes = np.where((ends.hour == 0) & (ends.minute == 0), 24 * 60, ends.hour * 60 + ends.minute)
    last_row: dict[tuple[str, object], int] = {}
    decision_row: dict[tuple[object, object], int] = {}  # (symbol window or None, label): the day's last grid row
    symbols = [str(symbol) for symbol in frame.index.get_level_values(1)]
    for k, (symbol, row) in enumerate(zip(symbols, rows)):
        if row < 0:
            continue
        for key in {None, *windows}:
            own = windows.get(key)
            if own is None or any(start < minutes[k] <= end for start, end in own):
                decision_row[(key, labels[row])] = max(decision_row.get((key, labels[row]), -1), int(row))
        own = windows.get(symbol)
        if own is not None and not any(start < minutes[k] <= end for start, end in own):
            continue  # outside the symbol's own Session window: not a bar of its day
        key = (symbol, labels[row])
        last_row[key] = max(last_row.get(key, -1), int(row))
    daily_only = ((options or {}).get("tf_data") or {}).get("1d")
    if daily_only is not None:
        day_last = {label: int(row) for row, label in enumerate(labels)}
        for date, symbol in daily_only.index:
            label = int(pd.Timestamp(date).strftime("%Y%m%d"))
            if label in day_last:  # its own Session window ends its day at the window's last grid row
                own_last = decision_row.get((str(symbol), label)) if str(symbol) in windows else None
                last_row.setdefault((str(symbol), label), day_last[label] if own_last is None else own_last)
    by_name = {row.get("strategy_name"): row for row in cand_rows}
    expected = []
    for row in ref_rows:
        name = row.get("strategy_name")
        if name not in daily or name not in by_name:
            continue
        pieces: dict[tuple, list] = {}
        for trade in by_name[name].get("trades") or []:
            pieces.setdefault((trade["symbol"], trade["entry_date"]), []).append(trade)
        for trade in row.get("trades") or []:
            same = pieces.get((trade["symbol"], trade["entry_date"])) or []
            match = next((t for t in same if t["exit_date"] == trade["exit_date"]), None)
            if match is None or match["bars_held"] != trade["bars_held"] - 1:
                continue
            exit_row, symbol = int(match["exit_date"]), str(match["symbol"])
            if last_row.get((symbol, labels[exit_row])) != exit_row:
                continue
            window = symbol if symbol in windows else None
            if decision_row.get((window, labels[exit_row]), exit_row) > exit_row:
                continue  # the day decides after this exit: both cores leave its close out
            piece = (name, match["symbol"], match["entry_date"], match["exit_date"])
            expected.append(ExpectedDifference(
                candidate_values={"bars_held": match["bars_held"]},
                predicate=lambda b, piece=piece: (b["strategy"], b["symbol"], b["entry_date"],
                                                  b["exit_date"]) == piece))
    return expected


def python_close_rule_plus_one(strategies):
    """[PY]'s reference for KNOWN_BUGS Daily-Intraday-1 case 3: each Daily close-time `BarsHeld >= k` raised to k + 1.

    On a Daily clock over intraday bars a close-time ExitRule (ThisClose, and NextClose, which this clock decides
    during its fill row) is read during the day's last row: Rust counts the closes held before that row, [PY]
    counts the row's own close too (RUST_CORE_SEMANTICS 4.3 "Read during a row, cases 1, 3 and 5"). On a day with
    its last bar Rust's `BarsHeld >= k` then decides exactly as [PY]'s `BarsHeld >= k + 1`, so a case reaching
    case 3 keeps its strict compare against [PY] run on these copies: the exits, every knock-on through sizing, the
    other strategies and the accounting still compare strictly (the exit's Bars through
    `daily_last_row_bars_held`). A close-time rule reading BarsHeld in another form is refused, not guessed.
    """
    import dataclasses
    import re

    shifted = []
    for strategy in strategies:
        rule = strategy.exit_rule or ""
        if (strategy.decision_timeframe == "1d" and strategy.exit_time in ("this_close", "next_close")
                and "BarsHeld" in rule):
            raised = re.sub(r"BarsHeld >= (\d+)", lambda m: f"BarsHeld >= {int(m.group(1)) + 1}", rule)
            if "BarsHeld" in re.sub(r"BarsHeld >= \d+", "", rule):
                raise ValueError(f"{strategy.name}: only `BarsHeld >= k` close-time rules shift: {rule!r}")
            strategy = dataclasses.replace(strategy, exit_rule=raised)
        shifted.append(strategy)
    return shifted
