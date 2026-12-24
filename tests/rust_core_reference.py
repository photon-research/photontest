"""Expose Python's recorded carry to strict Rust comparisons, only during tests.

The Python result builder does not publish the native core's carry fields. This
fixture observes its existing ledger and diagnostic hooks; it never derives a
reference component from candidate results or from an equity residual.
"""
import numpy as np
import pytest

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
