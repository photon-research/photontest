"""Comparing a saved run with a trade file gives the answer the command gives for the same script and file."""
import json

import pandas as pd
import photondesk.main as main
from tests.test_script_reports import SCRIPT, book, run_test  # noqa: F401  (book: a real store, run manager and client)
from tests.test_script_sweeps import desk  # noqa: F401


async def test_a_file_beside_a_saved_run_gives_the_commands_answer(book, tmp_path, capsys):  # noqa: F811
    from photontest.cli import main as command

    client, base, path, bars = book
    script = SCRIPT + "Benchmark: Hold\n    Side: Long\n    EntrySetup: Symbol = $AAA\n"
    path.write_text(script)
    await client.put(base + "/source", json={"source_text": script, "source_format": "rts"})
    run = await run_test(client, base)
    trades = pd.DataFrame(run["trades"])
    assert set(trades["strategy_name"]) == {"Trend", "Hold"}
    listed = pd.DataFrame({"Strategy": trades["strategy_name"], "Symbol": trades["symbol"], "Side": "Long", "DateIn": trades["entry_date"].str[:10], "QtyIn": trades["shares"],
                           "PriceIn": trades["entry_price"], "DateOut": trades["exit_date"].str[:10], "PriceOut": trades["exit_price"], "Profit": trades["pnl"],
                           "Reason": trades["exit_kind"].replace({"end_of_data": "end of test", "eod": "end of test"})})

    async def both(table):
        """The app's answer, after checking that it is the command's."""
        table.to_csv(tmp_path / "list.csv", index=False)
        capsys.readouterr()
        assert command(["import-trades", str(tmp_path / "list.csv"), "--against", str(path), "--data", str(bars), "--json"]) == 0
        said = json.loads(capsys.readouterr().out)
        answer = await client.post(f"{base}/runs/{run['id']}/compare-file", json={"name": "list.csv", "text": (tmp_path / "list.csv").read_text()})
        assert answer.status_code == 200, answer.text
        assert {**answer.json(), "orders": None} == {**said, "orders": None}
        pd.testing.assert_frame_equal(pd.DataFrame(answer.json()["orders"]), pd.DataFrame(said["orders"]))
        return answer.json()

    same = await both(listed)
    assert "Left out: Hold of the file, not a strategy of your run." in same["notes"]
    assert same["line"].startswith("The same trades.") and not any(row["differs"] for row in same["orders"])
    lost = await both(listed.drop(index=listed.index[listed["Strategy"] == "Trend"][4]))
    assert lost["orders"][lost["first"]]["differs"] and sum(row["differs"] for row in lost["orders"]) == 2
    close = pd.read_csv(bars).set_index(["Date", "Symbol"])["Close"]
    listed = listed[listed["Strategy"] == "Trend"]
    late = await both(listed.assign(PriceIn=[close[key] for key in zip(listed["DateIn"], listed["Symbol"])]))
    assert "The file trades at the close, your run at the open." in late["line"]
    # The file of a live book (photontest-live trades): a broker's prices, a trade still open and one whose strategy is not known.
    live = pd.DataFrame({"strategy": listed["Strategy"], "symbol": listed["Symbol"], "side": "long", "quantity": listed["QtyIn"],
                         "entry_time": listed["DateIn"] + " 09:30:01", "exit_time": listed["DateOut"] + " 09:30:01", "entry_price": listed["PriceIn"] * 1.0004,
                         "exit_price": listed["PriceOut"] * 0.9996, "fees": None, "pnl": listed["Profit"], "entry_time_utc": listed["DateIn"] + " 14:30:01"})
    still = listed["Reason"] == "end of test"
    live.loc[still, ["exit_time", "exit_price", "pnl"]] = None
    live.loc[live.index[2], "strategy"] = None
    traded = await both(live)
    assert traded["line"].startswith("The same trades.") and traded["line"].endswith("agree in day and shares.")
    assert "The file's fills are 4.0 bp worse than the run's on average." in traded["notes"]


async def test_a_weight_strategys_fills_are_compared_once_and_on_their_own_days(book, tmp_path, capsys):  # noqa: F811
    from photontest.cli import main as command

    client, base, path, bars = book
    script = SCRIPT.replace("StartDate: Earliest", "StartDate: 2022-04-01") + (
        "Strategy: Held\n    DynamicSizing: True\n    QtyType: Percent\n    Quantity: IF(Symbol = $AAA and C > Slow, 40, 0)\n")
    path.write_text(script)
    await client.put(base + "/source", json={"source_text": script, "source_format": "rts"})
    run = await run_test(client, base)
    assert run["target"]["fills"] and {trade["exit_kind"] for trade in run["trades"]} > {"target"}
    (tmp_path / "one.csv").write_text("Date,Symbol,Side,Shares,Price\n2022-04-04,AAA,buy,1,1\n2023-02-24,AAA,sell,1,1\n")
    capsys.readouterr()
    assert command(["import-trades", str(tmp_path / "one.csv"), "--against", str(path), "--data", str(bars), "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    answer = (await client.post(f"{base}/runs/{run['id']}/compare-file", json={"name": "one.csv", "text": (tmp_path / "one.csv").read_text()})).json()
    assert answer["line"] == said["line"] and answer["notes"] == said["notes"]
    pd.testing.assert_frame_equal(pd.DataFrame(answer["orders"]), pd.DataFrame(said["orders"]))
    main._run_store._conn.execute("UPDATE runs SET result_data = json_remove(result_data, '$.target.source_bar_offset')")  # as older versions kept it
    older = await client.post(f"{base}/runs/{run['id']}/compare-file", json={"name": "one.csv", "text": "Date,Symbol,Side,Shares,Price\n"})
    assert older.status_code == 400 and older.json()["detail"].endswith("Run it again to compare it with a file.")


async def test_what_cannot_be_read_is_said_in_the_programs_words(book):  # noqa: F811
    client, base, path, bars = book
    run = await run_test(client, base)
    url = f"{base}/runs/{run['id']}/compare-file"
    odd = await client.post(url, json={"name": "../odd.csv", "text": "Date,Ticker,Amount\n2022-03-01,AAA,3\n"})
    assert odd.status_code == 400 and odd.json()["detail"].startswith("I cannot read odd.csv. I need a day, a symbol, buy or sell")
    trade = run["trades"][0]
    order = f"Date,Symbol,Side,Shares,Price\n{trade['entry_date'][:10]},{trade['symbol']},buy,{trade['shares']},{trade['entry_price']}\n"
    assert not any("without the run's prices" in note for note in (await client.post(url, json={"name": "a.csv", "text": order})).json()["notes"])
    bars.write_text(bars.read_text() + "2023-03-01,AAA,50,51,49,50,1000000\n")
    changed = (await client.post(url, json={"name": "a.csv", "text": order})).json()
    assert changed["notes"][-1] == "Compared without the run's prices. The price file changed after this run."
    assert (await client.post(url.replace(run["id"], "none"), json={"name": "a.csv", "text": order})).status_code == 404
