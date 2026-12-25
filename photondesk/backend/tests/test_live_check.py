"""The free answer to "Can this script trade on paper?": that of ``photontest -check SCRIPT --live``, without PhotonLive."""
import json

from tests.test_script_reports import book, desk  # noqa: F401  (the fixtures: a real store, run manager and client)

from photontest.cli import main as photontest_command

SCRIPT = """Import:
    DataSource: Yahoo
    IncludeList: SPY
Settings:
    AccountType: Cash
Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, 200)
    ExitRule: C < MA(C, 200)
    EntryTime: NextOpen
    ExitTime: NextOpen
"""


async def test_the_app_gives_the_answer_of_the_free_command(book, capsys):  # noqa: F811
    client, base, path, _ = book
    for text, problems in ((SCRIPT, 0), (SCRIPT + "    ExitStop: FillPrice * 0.95\n", 1)):
        path.write_text(text)
        said = (await client.get(base + "/live-check")).json()
        assert len(said["problems"]) == problems and (said["script"] is None) == bool(problems)
        capsys.readouterr()
        photontest_command(["-check", str(path), "--live", "--json"])
        command = json.loads(capsys.readouterr().out)
        assert said == {key: command[key] for key in ("problems", "script")}
    assert said["problems"][0]["where"] == f"{path.name}:12"
    path.unlink()
    gone = await client.get(base + "/live-check")
    assert gone.status_code == 409 and "does not read any more" in gone.json()["detail"]
