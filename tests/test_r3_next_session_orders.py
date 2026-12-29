"""R3: a research call yields a next-session order list as a separate derived artifact.

The input is a reproducible re-evaluation of the final decision — the backtest plus one
synthetic next bar (engine Orders mode), the same engine step a live engine-path deployment
takes — because a completed Photon result deliberately publishes order_history empty and
adding order state to the canonical result schema would put result byte-identity at risk for
a derived artifact. The book is the backtest's own from the data start, so the default test
strategy signals only on the final bar (flat before it).

Acceptance pinned here: a research call yields the list; a limit strategy exports limit
prices rather than degrading to market; provenance is machine-readable in the schema AND
visible in the CSV rows; the canonical result schema is untouched (nothing here reads or
writes a backtest result); no broker extras are required (the imports are pure photontest).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.research.next_session_orders import (
    GENERATION_MODE,
    build_next_session_orders,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _panel(bars: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(bars):
        for offset, symbol in enumerate(("AAA", "BBB")):
            c = 100.0 + offset * 5.0 + np.sin((i + offset) / 2.5) * 4.0 + i * 0.2
            rows.append(
                (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), symbol,
                 c - 0.5, c + 1.0, c - 1.0, c, 1_000_000.0)
            )
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )


def _strategy(**overrides) -> AdvancedStrategy:
    params = dict(
        name="orders",
        side="long",
        entry_setup="BarNum >= 40",
        exit_rule="bars_held >= 5",
        max_positions=2,
        qty_type="percent",
        quantity=0.4,
    )
    params.update(overrides)
    strategy = AdvancedStrategy(**params)
    strategy.symbols = ["AAA", "BBB"]
    return strategy


def test_a_research_call_yields_a_next_session_list(tmp_path) -> None:
    output = tmp_path / "orders.csv"
    sheet = build_next_session_orders(
        [_strategy()], _panel(), equity=100_000.0, output=output
    )

    assert sheet["row_count"] > 0, "an always-true entry produced no next-session orders"
    assert sheet["generation_mode"] == GENERATION_MODE
    assert sheet["deployment_id"] == "research"
    assert sheet["equity_used"] == 100_000.0
    for row in sheet["orders"]:
        assert row["action"] in {"BUY", "SELL"}
        assert row["quantity"] > 0
        assert GENERATION_MODE in row["metadata_json"], (
            "provenance is not visible in the CSV row — a title-row label is not a control"
        )
    text = output.read_text(encoding="utf-8")
    assert GENERATION_MODE in text


def test_a_limit_strategy_exports_limit_prices() -> None:
    sheet = build_next_session_orders(
        [_strategy(entry_limit="C * 0.99")], _panel(), equity=100_000.0
    )

    assert sheet["row_count"] > 0
    limit_rows = [r for r in sheet["orders"] if r["order_type"].lower().startswith("limit")]
    assert limit_rows, "a limit strategy degraded to market orders"
    for row in limit_rows:
        assert row["limit_price"] is not None and row["limit_price"] > 0


def test_the_canonical_result_schema_is_untouched() -> None:
    """The derived artifact must not leak order state into backtest results."""
    from photontest.engine.run import run_backtest

    result = run_backtest([_strategy()], _panel(), initial_capital=100_000.0)
    result = result[0] if isinstance(result, list) else result
    assert result.get("order_history") == [], (
        "the canonical result grew order state; R3 requires a separate derived artifact"
    )


def test_a_signal_true_only_on_the_final_bar_is_exported() -> None:
    """Final review, finding 2: a signal firing only on the final completed bar must
    produce an order for the next session (not be lost to an N-1 alignment)."""
    panel = _panel(bars=40)
    last_date = panel.index.get_level_values(0).max()
    # True only on the very last completed bar: BarNum == 40 (1-based over 40 bars).
    strategy = _strategy()

    sheet = build_next_session_orders([strategy], panel, equity=100_000.0)
    assert sheet["row_count"] > 0, (
        "a signal that fired only on the final completed bar produced no next-session order"
    )
    # And the target session is the NEXT business day, not the last observed one.
    assert sheet["session_id"] > last_date.strftime("%Y-%m-%d")


def test_final_bar_limit_prices_off_the_last_close_not_the_penultimate() -> None:
    panel = _panel(bars=40)
    closes = panel["C"].groupby(level=1).tail(1)
    strategy = _strategy(entry_limit="C * 0.99")

    sheet = build_next_session_orders([strategy], panel, equity=100_000.0)
    limit_rows = [r for r in sheet["orders"] if r["limit_price"] is not None]
    assert limit_rows
    expected = {
        str(symbol): float(close) * 0.99
        for (_, symbol), close in closes.items()
    }
    for row in limit_rows:
        # rel=1e-6, not 1e-9: the engine compiles price matrices as float32, so the
        # exported limit carries float32 precision. A penultimate-bar mistake differs in the
        # first few digits, far outside this tolerance.
        assert row["limit_price"] == pytest.approx(expected[row["symbol"]], rel=1e-6), (
            f"{row['symbol']}: limit priced off a stale bar "
            f"({row['limit_price']} != {expected[row['symbol']]})"
        )


def test_the_sheet_sells_the_positions_it_is_given_and_only_those() -> None:
    held = [{"strategy": "orders", "symbol": "AAA", "shares": 60, "day": "2024-02-01", "price": 104.0}]
    sheet = build_next_session_orders([_strategy(entry_setup="0", exit_rule="1")], _panel(), equity=100_000.0, positions=held)
    assert [(row["action"], row["symbol"], row["quantity"]) for row in sheet["orders"]] == [("SELL", "AAA", 60)]
    assert sheet["positions_snapshot"] == {"AAA": 60}
    with pytest.raises(ValueError, match="rows of strategy"):
        build_next_session_orders([_strategy()], _panel(), equity=100_000.0, positions={"AAA": object()})


def test_the_sheet_starts_from_the_stated_flat_book_not_simulated_holdings() -> None:
    # Review w5 #1: a backtest position must not become a SELL of holdings the
    # caller does not have, and earlier simulated PnL must not change the sizing.
    held_then_exit = _strategy(entry_setup="BarNum == 30", exit_rule="BarNum >= 40")
    assert build_next_session_orders([held_then_exit], _panel(), equity=100_000.0)["row_count"] == 0

    round_trip_first = _strategy(entry_setup="BarNum == 10 or BarNum >= 40", exit_rule="BarNum == 20")
    flat_only = _strategy()
    sized = {r["symbol"]: r["quantity"]
             for r in build_next_session_orders([round_trip_first], _panel(), equity=100_000.0)["orders"]}
    expected = {r["symbol"]: r["quantity"]
                for r in build_next_session_orders([flat_only], _panel(), equity=100_000.0)["orders"]}
    assert sized and sized == pytest.approx(expected)


def test_rows_decided_on_the_synthetic_bar_are_refused(monkeypatch) -> None:
    # Review w5 #2: an order whose decision depends on the synthetic next bar is
    # not an order to send.
    from types import SimpleNamespace
    import photontest.engine.orders_mode as orders_mode

    row = dict(timestamp=pd.Timestamp("2024-02-10"), strategy="orders", symbol="AAA", action="entry",
               side="long", order_type="market", boundary="open", quantity=10.0, reference_price=1.0,
               stop_price=None, limit_price=None, attached=False, determined=False, order_key="k")
    fake = SimpleNamespace(timestamp=pd.Timestamp("2024-02-10"), undetermined={},
                           orders=pd.DataFrame([row]))
    monkeypatch.setattr(orders_mode, "emit_next_bar_orders", lambda *args, **kwargs: fake)
    with pytest.raises(ValueError, match="synthetic"):
        build_next_session_orders([_strategy()], _panel(), equity=100_000.0)


def test_a_date_only_session_id_works_with_timezone_aware_data() -> None:
    # Review w5 #5: a naive session date against tz-aware bars raised TypeError.
    panel = _panel()
    panel.index = panel.index.set_levels(panel.index.levels[0].tz_localize("UTC"), level=0)
    sheet = build_next_session_orders([_strategy()], panel, equity=100_000.0, session_id="2024-02-10")
    assert sheet["row_count"] > 0 and sheet["session_id"] == "2024-02-10"


@pytest.mark.parametrize("fields, rows, said", [
    ({"entry_time": "this_close"}, 0, "This book trades next at the close of 2024-02-10; this sheet lists orders for the open only."),
    ({"position_mode": "target", "qty_type": "weight", "quantity": 1.0, "quantity_expr": "0.25", "entry_time": "this_close",
      "exit_time": "this_close", "entry_setup": None, "exit_rule": None}, 0,
     "This book trades next at the close of 2024-02-10; this sheet lists orders for the open only."),
    ({}, 2, None)])
def test_a_book_that_trades_at_the_close_says_so_instead_of_an_empty_sheet(fields, rows, said) -> None:
    sheet = build_next_session_orders([_strategy(**fields)], _panel(), equity=100_000.0, options={"core": "rust_only"})
    assert (sheet["row_count"], sheet.get("note")) == (rows, said)


@pytest.mark.parametrize("core", ["rust", "rust_only"])
def test_one_strategy_needs_no_list(core) -> None:
    alone, listed = (build_next_session_orders(given, _panel(), equity=100_000.0, options={"core": core})["orders"]
                     for given in (_strategy(), [_strategy()]))
    assert alone and [(row["symbol"], row["quantity"]) for row in alone] == [(row["symbol"], row["quantity"]) for row in listed]
