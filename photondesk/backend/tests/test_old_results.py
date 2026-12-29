"""A saved run that a later version corrected says so."""
import json

from tests.test_script_reports import SCRIPT, book, desk, run_test  # noqa: F401  (the fixtures: a real store, run manager and client)

import photondesk.main as main

CONCERNED = SCRIPT + "    ExitLimit: FillPrice * 1.5\n    ExitLimitQty: Shares / 2\n"
PARTS = "0.11.1: A part of a position is rounded to the nearest lot; the last share used to stay."
PAID = ("0.13.1: On the day of the buy a stop or target with FillPrice counted from the close before, or from the order's price, not from the price "
        "paid.")


def as_made_with(run_id, version):
    """The stored run as an older version left it."""
    store = main._run_store
    row = store._conn.execute("SELECT result_data FROM runs WHERE id = ?", (run_id,)).fetchone()
    kept = json.loads(row["result_data"])
    kept["rts"]["photontest_version"] = version
    store._conn.execute("UPDATE runs SET result_data = ? WHERE id = ?", (json.dumps(kept), run_id))
    store._conn.commit()


async def test_an_old_run_says_what_concerns_it(book):  # noqa: F811
    client, base, path, bars = book
    await client.put(base + "/source", json={"source_text": CONCERNED, "source_format": "rts"})
    run = await run_test(client, base)
    assert (await client.get(base + "/corrections")).json() == {}  # made with this version
    for version in ("0.10.6", None):  # None: a run that kept no version is older than the list
        as_made_with(run["id"], version)
        assert (await client.get(base + "/corrections")).json() == {run["id"]: {"made_with": version, "said": [PARTS, PAID]}}
    assert (await client.post(f"{base}/runs/{run['id']}/reports/again")).status_code == 422  # no such report
