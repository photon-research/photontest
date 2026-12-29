"""`photontest share`: the page data, what goes out, and the upload/update/delete calls (against a local fake)."""

from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import share
from photontest.share_cli import main as share_main

SYMBOLS = ["SPY", "QQQ", "TLT", "GLD"]


def _equity(days: int = 900, start: str = "2018-01-02", warmup: int = 30) -> pd.Series:
    index = pd.bdate_range(start, periods=days)
    rng = np.random.default_rng(7)
    steps = np.concatenate([np.zeros(warmup), rng.normal(0.0004, 0.008, days - warmup)])
    return pd.Series(100_000 * np.exp(np.cumsum(steps)), index=index)


def _trades(equity: pd.Series, count: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = equity.index[40:-5]
    entries = sorted(rng.choice(len(dates) - 5, count, replace=False))
    rows = []
    for i, at in enumerate(entries):
        side = "long" if i % 4 else "short"
        entry = 100 + i
        exit_ = entry * (1 + rng.normal(0.004, 0.02))
        sign = 1 if side == "long" else -1
        rows.append({"strategy": "Trend" if i % 2 else "Dip", "symbol": SYMBOLS[i % len(SYMBOLS)], "side": side,
                     "entry_time": dates[at], "exit_time": dates[at + 3], "entry_price": entry, "exit_price": exit_,
                     "quantity": 10.0, "pnl": sign * (exit_ - entry) * 10, "commission": 0.0, "funding": None,
                     "exit_reason": "market"})
    return pd.DataFrame(rows)


SCRIPT = """// A test book.
Settings:
    DataFile: /home/someone/data/etfs.parquet
    BarSize: Daily
    StartDate: Earliest
    AccountSize: 100000

Parameters:
    Lookback: 20

Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, Lookback)
"""


@pytest.fixture()
def cli_results(tmp_path: Path) -> Path:
    """A folder as `photontest -test SCRIPT --output DIR` writes it."""
    folder = tmp_path / "results"
    folder.mkdir()
    equity = _equity()
    pd.DataFrame({"time": equity.index, "equity": equity.to_numpy(),
                  "drawdown_pct": ((1 - equity / equity.cummax()) * 100).to_numpy()}).to_csv(
        folder / "equity.csv", index=False)
    _trades(equity).to_csv(folder / "trades.csv", index=False)
    pd.DataFrame([
        {"result": "PORTFOLIO", "role": "book", "trades": 40, "net_profit": 1.0, "annual_return_pct": 9.5,
         "max_drawdown_pct": 12.25, "sharpe": 0.91, "final_equity": 2.0},
        {"result": "Trend", "role": "strategy", "trades": 20, "net_profit": 1.0, "annual_return_pct": 5.0,
         "max_drawdown_pct": 8.0, "sharpe": 0.7, "final_equity": 1.0},
        {"result": "Dip", "role": "strategy", "trades": 20, "net_profit": 1.0, "annual_return_pct": 4.0,
         "max_drawdown_pct": 6.0, "sharpe": 0.6, "final_equity": 1.0},
        {"result": "UNALLOCATED_CASH", "role": "strategy", "trades": 0, "net_profit": 0.0, "annual_return_pct": 0.0,
         "max_drawdown_pct": 0.0, "sharpe": 0.0, "final_equity": 1.0},
    ]).to_csv(folder / "summary.csv", index=False)
    return folder


def test_the_cli_own_files_win_over_a_script_export_of_the_same_name(cli_results: Path) -> None:
    (cli_results / "equity.csv").rename(cli_results / "photontest_equity.csv")
    pd.DataFrame({"time": ["2020-01-01"], "equity": [-5]}).to_csv(cli_results / "equity.csv", index=False)
    later = (cli_results / "equity.csv").stat().st_mtime + 1  # the script's export comes first, -test's file last
    os.utime(cli_results / "photontest_equity.csv", (later, later))
    assert share.build_payload(share.load(cli_results))["equity"]["v"][0] == 100


@pytest.fixture()
def quickstart_results(tmp_path: Path) -> Path:
    """A folder as `photontest quickstart` writes it."""
    folder = tmp_path / "classic_etf_portfolio"
    folder.mkdir()
    book = _equity(warmup=0)
    spy = book * 0 + 100_000 * np.linspace(1, 1.3, len(book))
    pd.DataFrame({"book": book, "spy": spy, "equal_weight": spy, "gross_exposure": 0.5},
                 index=book.index.rename("date")).to_csv(folder / "equity.csv")
    trades = _trades(book).rename(columns={"entry_time": "entry_date", "exit_time": "exit_date"})
    trades.to_csv(folder / "trades.csv", index=False)
    (folder / "summary.json").write_text(json.dumps({
        "book_name": "Classic ETF Portfolio", "made_up": False, "core_path": "rust",
        "book": {"annual_return": 0.11, "max_drawdown": 0.116, "sharpe": 1.19, "trades": 40},
        "spy": {"annual_return": 0.102, "max_drawdown": 0.552, "sharpe": 0.59},
        "data": {"path": "/home/someone/PhotonTest/scripts/data/quickstart_etfs.parquet"},
    }))
    return folder


# --- the page data --------------------------------------------------------------------------------------------------


def test_cli_results_become_page_data(cli_results: Path) -> None:
    payload = share.build_payload(share.load(cli_results))
    assert payload["v"] == 1 and payload["kind"] == "backtest"
    assert payload["title"] == "results"
    # The engine's own numbers, as the terminal showed them.
    assert payload["metrics"]["annual_return"] == pytest.approx(0.095)
    assert payload["metrics"]["max_drawdown"] == pytest.approx(0.1225)
    assert payload["metrics"]["sharpe"] == pytest.approx(0.91)
    assert payload["metrics"]["trades"] == 40
    # Growth of 100 from the bar before the first change (the flat warm-up is left out).
    equity = payload["equity"]
    assert equity["v"][0] == 100
    assert equity["t"][0] == "2018-02-12"  # bar 29 of the business days from 2018-01-02
    assert len(equity["t"]) == len(equity["v"]) <= share.LIMITS["points"]
    names = [row["name"] for row in payload["strategies"]]
    assert names == ["Trend", "Dip"]
    assert payload["trades"]["count"] == 40 and payload["trades"]["long"] == 30 and payload["trades"]["short"] == 10
    assert {name for name, _ in payload["trades"]["top"]} == set(SYMBOLS)
    assert payload["script"] is None and payload["public"] is False
    assert payload["period"]["bars"] == "daily"


def test_quickstart_folder_has_the_spy_line_and_its_numbers(quickstart_results: Path) -> None:
    payload = share.build_payload(share.load(quickstart_results))
    assert payload["title"] == "Classic ETF Portfolio"
    assert payload["metrics"]["sharpe"] == pytest.approx(1.19)
    assert payload["benchmark"]["name"] == "SPY"
    assert len(payload["benchmark"]["v"]) == len(payload["equity"]["v"])
    assert payload["benchmark"]["v"][0] == 100
    assert payload["benchmark"]["metrics"]["max_drawdown"] == pytest.approx(0.552)
    assert payload["years"][0]["y"] == 2018 and "b" in payload["years"][0]
    assert payload["made_with"]["core"] == "rust"
    assert -1 <= payload["metrics"]["correlation"] <= 1 and payload["metrics"]["beta"] is not None
    assert payload["benchmark"]["metrics"]["underwater_days"] == 0  # the made-up SPY line only rises
    trades = payload["trades"]
    assert trades["avg_trade_net"] is not None and trades["avg_trade_net"] <= trades["avg_trade"] + 1e-9


def test_made_up_quickstart_prices_are_not_shared(quickstart_results: Path) -> None:
    summary = json.loads((quickstart_results / "summary.json").read_text())
    (quickstart_results / "summary.json").write_text(json.dumps({**summary, "made_up": True}))
    with pytest.raises(share.ShareError, match="made-up"):
        share.load(quickstart_results)


def test_thinning_never_makes_a_drop_look_smaller() -> None:
    index = pd.bdate_range("2000-01-03", periods=8000)
    values = np.full(8000, 100.0)
    values[4001] = 200.0  # one narrow peak, then straight back: a 50 % drop that a thin chart could hide
    payload = share.build_payload(share.from_frames(pd.Series(values, index=index) * np.linspace(1, 1.01, 8000),
                                                    title="spike"))
    shown = np.array(payload["equity"]["v"])
    assert len(shown) <= share.LIMITS["points"]
    assert (1 - shown / np.maximum.accumulate(shown)).max() == pytest.approx(0.5, abs=0.01)
    assert payload["metrics"]["max_drawdown"] == pytest.approx(0.5, abs=0.01)


def test_thinning_keeps_first_last_and_the_deepest_drop() -> None:
    equity = _equity(days=6000, warmup=0)
    payload = share.build_payload(share.from_frames(equity, title="long"))
    points = payload["equity"]
    assert len(points["v"]) <= share.LIMITS["points"]
    assert points["t"][0] == f"{equity.index[0]:%Y-%m-%d}" and points["t"][-1] == f"{equity.index[-1]:%Y-%m-%d}"
    deepest = (equity / equity.cummax()).idxmin()
    assert f"{deepest:%Y-%m-%d}" in points["t"]
    assert points["v"][-1] == pytest.approx(round(equity.iloc[-1] / equity.iloc[0] * 100, 3))


def test_years_are_calendar_returns_of_the_full_series() -> None:
    index = pd.to_datetime(["2020-06-01", "2020-12-31", "2021-06-30", "2021-12-31"])
    payload = share.build_payload(share.from_frames(pd.Series([100.0, 110.0, 99.0, 121.0], index=index), title="y"))
    blank = [None] * 12
    assert payload["years"] == [
        {"y": 2020, "r": pytest.approx(0.1), "part": True, "m": blank[:5] + [0.0] + blank[6:11] + [pytest.approx(0.1, abs=1e-6)]},
        {"y": 2021, "r": pytest.approx(0.1), "m": blank[:5] + [pytest.approx(-0.1)] + blank[6:11] + [
            pytest.approx(121 / 99 - 1, abs=1e-6)]}]


def test_months_chain_into_the_year_and_drops_report_their_length() -> None:
    index = pd.bdate_range("2020-01-01", "2021-12-31")
    values = np.r_[np.linspace(100, 120, 120), np.linspace(120, 96, 60), np.linspace(96, 130, len(index) - 180)]
    payload = share.build_payload(share.from_frames(pd.Series(values, index=index), title="m"))
    for row in payload["years"]:
        assert np.prod([1 + m for m in row["m"] if m is not None]) - 1 == pytest.approx(row["r"], abs=1e-5)
    metrics = payload["metrics"]
    back = 121 + int(np.argmax(values[121:] >= 120))  # the first bar back at the old high
    assert metrics["underwater_days"] == (index[back - 1] - index[120]).days  # bar 120 is still at the high
    assert metrics["sortino"] > metrics["sharpe"] > 0


def test_metrics_from_frames_when_the_engine_gave_none() -> None:
    index = pd.bdate_range("2020-01-01", periods=505)
    equity = pd.Series(np.linspace(100, 121, 505), index=index)
    metrics = share.build_payload(share.from_frames(equity, title="m"))["metrics"]
    years = (index[-1] - index[0]).days / 365.25
    assert metrics["annual_return"] == pytest.approx(1.21 ** (1 / years) - 1, abs=1e-6)
    assert metrics["total_return"] == pytest.approx(0.21)
    assert metrics["max_drawdown"] == 0
    assert metrics["sharpe"] > 5


# --- privacy --------------------------------------------------------------------------------------------------------


def test_hide_symbols_leaves_no_symbol_anywhere(quickstart_results: Path) -> None:
    from photontest import quickstart

    source = share.load(quickstart_results)
    source.settings = share.script_settings(quickstart.SCRIPT.read_text()) + [("Bench", "spy"), ("File", "QQQ.csv")]
    source.title = "Qqq and SPY swing"
    # The shipped book's own strategy names hold symbols in mixed case.
    source.strategies = [{"name": name, "trades": 1} for name in ("SpyOrTlt", "IefMonthEnd", "TltMonthEnd", "Rotation")]
    payload = share.build_payload(source, hide_symbols=True)
    text = json.dumps(payload).upper()
    for symbol in SYMBOLS:
        assert symbol not in text, symbol
    assert [row["name"] for row in payload["strategies"]] == [f"Strategy {n}" for n in range(1, 5)]
    assert payload["benchmark"]["name"] == "Benchmark"
    assert payload["trades"]["top"] == [] and payload["trades"]["count"] == 40


def test_script_goes_out_only_when_asked(tmp_path: Path, cli_results: Path) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = SCRIPT, "book.rts"
    assert share.build_payload(source)["script"] is None
    payload = share.build_payload(source, with_script=True)
    assert payload["script"]["name"] == "book.rts"
    # The user name in a home-folder path is cut; the rest of the script is as written.
    assert payload["script"]["text"] == SCRIPT.replace("/home/someone/", "~/")
    assert payload["script"]["data_files"] == ["etfs.parquet"]
    with pytest.raises(share.ShareError, match="symbols"):
        share.build_payload(source, with_script=True, hide_symbols=True)


def test_settings_keep_file_names_not_paths() -> None:
    pairs = dict(share.script_settings(SCRIPT))
    assert pairs["DataFile"] == "etfs.parquet"
    assert pairs["BarSize"] == "Daily" and pairs["Lookback"] == "20"
    assert "AccountSize" not in pairs  # money amounts stay home
    assert dict(share.script_settings("Settings:\n    AccountType: Margin\n    StartingCapital: 5000\n")) == {
        "AccountType": "Margin"}


def test_preview_lists_what_goes_out(cli_results: Path) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = SCRIPT + "    SaveTradesAs: trades.csv\n", "book.rts"
    text = share.preview_text(share.build_payload(source, with_script=True))
    assert "the script book.rts" in text and "/home/someone" not in text
    assert "saves files" in text
    plain = share.preview_text(share.build_payload(source))
    assert "script" not in plain.split("Not sent")[0].lower()
    assert "Not sent" in plain and "ask search engines to leave it out" in plain


def test_no_local_path_leaves_the_computer(quickstart_results: Path) -> None:
    payload = share.build_payload(share.load(quickstart_results))
    assert "/home/" not in json.dumps(payload) and str(Path.home()) not in json.dumps(payload)


def test_too_big_is_refused_before_upload(cli_results: Path) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = "// x\n" * 30_000, "big.rts"
    with pytest.raises(share.ShareError, match="script is too big"):
        share.build_payload(source, with_script=True)


def test_digest_is_stable_and_changes_with_the_data(cli_results: Path) -> None:
    source = share.load(cli_results)
    first, again = share.build_payload(source), share.build_payload(share.load(cli_results))
    assert share.digest(first) == share.digest(again)
    assert share.digest(first) != share.digest(share.build_payload(source, public=True))


# --- the service (a local fake with the Worker's contract) ---------------------------------------------------------


class _Fake(BaseHTTPRequestHandler):
    shares: dict[str, dict] = {}
    cards: dict[str, bytes] = {}

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, body: dict | None = None) -> None:
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self, share_id: str) -> dict:
        import base64

        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "card" in body:
            self.cards[share_id] = base64.b64decode(body.pop("card"))
        return body

    def _owned(self) -> str | None:
        share_id = self.path.rsplit("/", 1)[-1]
        found = self.shares.get(share_id)
        if found is None:
            self._send(404, {"error": "no such share"})
            return None
        if self.headers.get("Authorization") != f"Bearer tok-{share_id}":
            self._send(403, {"error": "wrong token"})
            return None
        return share_id

    def do_POST(self) -> None:
        share_id = f"id{len(self.shares):08d}"
        self.shares[share_id] = self._body(share_id)
        self._send(201, {"id": share_id, "url": f"http://{self.headers['Host']}/r/{share_id}", "token": f"tok-{share_id}"})

    def do_PUT(self) -> None:
        if share_id := self._owned():
            self.shares[share_id] = self._body(share_id)
            self._send(200, {"id": share_id, "url": f"http://{self.headers['Host']}/r/{share_id}"})

    def do_DELETE(self) -> None:
        if share_id := self._owned():
            del self.shares[share_id]
            self._send(204)

    def do_GET(self) -> None:
        found = self.shares.get(self.path.rsplit("/", 1)[-1])
        self._send(200, found) if found else self._send(404, {"error": "no such share"})


@pytest.fixture()
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _Fake.shares, _Fake.cards = {}, {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("PHOTONTEST_SHARE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("PHOTONTEST_SHARE_STORE", str(tmp_path / "config" / "shares.json"))
    yield _Fake.shares
    server.shutdown()


def test_upload_update_delete_and_the_token_file(service: dict, cli_results: Path, tmp_path: Path) -> None:
    payload = share.build_payload(share.load(cli_results))
    made = share.upload(payload)
    assert made["url"].endswith(f"/r/{made['id']}") and service[made["id"]] == payload
    store = tmp_path / "config" / "shares.json"
    assert stat.S_IMODE(os.stat(store).st_mode) == 0o600
    saved = share.saved_shares()
    assert [entry["id"] for entry in saved] == [made["id"]] and saved[0]["token"] == made["token"]
    assert "token" not in json.dumps(service)  # the token is ours; the server keeps only its hash

    changed = {**payload, "title": "renamed"}
    share.update(made["id"], changed)
    assert service[made["id"]]["title"] == "renamed"
    assert share.fetch(made["id"])["title"] == "renamed"

    share.delete(made["id"])
    assert service == {} and share.saved_shares() == []


def test_unknown_id_says_so(service: dict) -> None:
    with pytest.raises(share.ShareError, match="no saved token"):
        share.delete("nope")


def test_server_errors_reach_the_user(service: dict, cli_results: Path) -> None:
    made = share.upload(share.build_payload(share.load(cli_results)))
    store = Path(os.environ["PHOTONTEST_SHARE_STORE"])
    store.write_text(json.dumps([{**share.saved_shares()[0], "token": "wrong"}]))
    with pytest.raises(share.ShareError, match="wrong token"):
        share.delete(made["id"])


# --- the command ----------------------------------------------------------------------------------------------------


def test_cli_asks_nothing_and_uploads_nothing_without_a_terminal(service: dict, cli_results: Path,
                                                                   capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results)]) == 2
    out = capsys.readouterr()
    assert "Nothing was uploaded" in out.err and service == {}


def test_cli_dry_run_json_shows_the_exact_data(service: dict, cli_results: Path,
                                               capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results), "--dry-run", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["payload"]["title"] == "results" and shown["digest"] == share.digest(shown["payload"])
    assert "Sent" in shown["preview"] and service == {}


def test_cli_yes_uploads_and_prints_the_link_and_delete_command(service: dict, cli_results: Path,
                                                                capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results), "--yes", "--title", "My book", "--public"]) == 0
    out = capsys.readouterr().out
    (share_id, stored), = service.items()
    assert stored["title"] == "My book" and stored["public"] is True
    assert f"/r/{share_id}" in out and f"photontest share delete {share_id}" in out
    assert "search engines may list it" in out
    url = f"{os.environ['PHOTONTEST_SHARE_URL']}/r/{share_id}"
    assert f"[![PhotonTest backtest]({url}/badge.svg)]({url})" in out
    assert _Fake.cards[share_id][:8] == b"\x89PNG\r\n\x1a\n"  # the link picture went with the page


def test_the_link_picture_is_a_1200_by_630_png(quickstart_results: Path) -> None:
    import io
    import struct

    from PIL import Image

    card = share.render_card(share.build_payload(share.load(quickstart_results)))
    assert card[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", card[16:24]) == share.CARD_SIZE
    picture = Image.open(io.BytesIO(card))
    picture.load()  # every pixel decodes: a picture a chat app can show
    assert picture.size == share.CARD_SIZE
    assert len(card) <= share.LIMITS["card_bytes"]


def test_without_pillow_the_page_still_goes_out(service: dict, cli_results: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture) -> None:
    def missing(payload):
        raise ImportError("No module named 'PIL'")

    monkeypatch.setattr(share, "render_card", missing)
    assert share_main([str(cli_results), "--yes"]) == 0
    assert len(service) == 1 and _Fake.cards == {}


def test_the_preview_names_the_picture_file(service: dict, cli_results: Path, capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results), "--dry-run", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert Path(shown["card"]).read_bytes()[:4] == b"\x89PNG" and "Link picture" in shown["preview"]


def test_cli_asks_at_a_terminal(service: dict, cli_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert share_main([str(cli_results)]) == 1 and service == {}
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert share_main([str(cli_results)]) == 0 and len(service) == 1


def test_cli_with_script_needs_a_script(service: dict, cli_results: Path, capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results), "--with-script", "--yes"]) == 2
    assert "photontest share my.rts --with-script" in capsys.readouterr().err and service == {}


def test_cli_update_list_delete(service: dict, cli_results: Path, capsys: pytest.CaptureFixture) -> None:
    assert share_main([str(cli_results), "--yes"]) == 0
    (share_id,) = service
    assert share_main(["update", share_id, str(cli_results), "--yes", "--title", "Day 2"]) == 0
    assert service[share_id]["title"] == "Day 2"
    capsys.readouterr()
    assert share_main(["list"]) == 0
    assert share_id in capsys.readouterr().out
    assert share_main(["delete", share_id]) == 0 and service == {}


# --- rerun ----------------------------------------------------------------------------------------------------------


def _shared_script(cli_results: Path, text: str) -> str:
    source = share.load(cli_results)
    source.script_text, source.script_name = text, "their book.rts"
    return share.upload(share.build_payload(source, with_script=True))["id"]


def test_rerun_does_not_run_a_script_that_saves_files(service: dict, cli_results: Path, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    share_id = _shared_script(cli_results, SCRIPT + "    SaveTradesAs: ~/.bashrc\n")
    monkeypatch.setattr("photontest.cli.main", lambda argv: pytest.fail("must not run"))
    assert share_main(["rerun", share_id]) == 2
    assert "was not run" in capsys.readouterr().err
    saved = tmp_path / "home" / "PhotonTest" / "shared" / share_id / "their_book.rts"
    assert "SaveTradesAs" in saved.read_text()  # kept, so the person can read it


def test_rerun_names_the_data_file_it_needs(service: dict, cli_results: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    share_id = _shared_script(cli_results, SCRIPT)
    monkeypatch.setattr("photontest.cli.main", lambda argv: pytest.fail("must not run"))
    assert share_main(["rerun", share_id]) == 2
    assert "--bind '~/data/etfs.parquet=/path/to/your/file'" in capsys.readouterr().err


def test_rerun_runs_the_script_and_compares(service: dict, cli_results: Path, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import shutil

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    share_id = _shared_script(cli_results, "Settings:\n    BarSize: Daily\n")
    ran = []

    def fake_run(argv):
        ran.append(argv)
        shutil.copytree(cli_results, argv[argv.index("--output") + 1])
        return 0

    monkeypatch.setattr("photontest.cli.main", fake_run)
    assert share_main(["rerun", f"https://photonresearch.dev/r/{share_id}"]) == 0
    assert ran[0][:4] == ["-test", str(tmp_path / "home/PhotonTest/shared" / share_id / "their_book.rts"),
                          "--core", "rust_only"]
    out = capsys.readouterr().out
    assert "Page" in out and "Yours" in out and "9.5%" in out


# --- PhotonDesk and MCP runs ----------------------------------------------------------------------------------------


def _desk_run() -> dict:
    equity = _equity(days=300, warmup=0)
    dates = [f"{d:%Y-%m-%d}" for d in equity.index]
    return {"metrics": {"CAGR": 0.0544, "MaxDD": 10.7, "Sharpe": 0.67, "Trades": 2, "PctWins": 0.5},
            "equity_series": {"dates": dates, "curves": {"Combined": list(equity), "Strategy: A [alloc]": list(equity),
                                                         "Benchmark: SPY": list(equity * 0.9)}},
            "trades": [{"entry_date": 3, "exit_date": 8, "entry_date_idx": 3, "exit_date_idx": 8, "symbol": "IWM",
                        "side": "long", "entry_price": 100.0, "exit_price": 101.0, "pnl": 10.0},
                       {"entry_date": 20, "exit_date": 25, "entry_date_idx": 20, "exit_date_idx": 25, "symbol": "QQQ",
                        "side": "short", "entry_price": 100.0, "exit_price": 102.0, "pnl": -20.0}],
            "strategy_metrics": [{"name": "A", "Trades": 1, "CAGR": 0.03, "MaxDD": 5.0, "Sharpe": 0.5},
                                 {"name": "B", "Trades": 1, "CAGR": 0.02, "MaxDD": 6.0, "Sharpe": 0.4}],
            "source_text": SCRIPT}


def test_a_desk_run_becomes_page_data() -> None:
    run = _desk_run()
    payload = share.build_payload(share.from_run(run, title="Desk book", script_name="book.rts"), with_script=True)
    assert payload["metrics"]["annual_return"] == pytest.approx(0.0544)
    assert payload["metrics"]["max_drawdown"] == pytest.approx(0.107)  # Desk's MaxDD is a percent
    assert payload["benchmark"]["name"] == "SPY"
    assert [row["name"] for row in payload["strategies"]] == ["A", "B"]
    assert payload["strategies"][1]["max_drawdown"] == pytest.approx(0.06)
    assert payload["trades"]["count"] == 2 and payload["trades"]["short"] == 1
    assert payload["trades"]["avg_hold_days"] == pytest.approx(7.0)  # 5 business days, a weekend between
    assert payload["script"]["name"] == "book.rts"
    assert ("BarSize", "Daily") in [tuple(pair) for pair in payload["settings"]]


@pytest.fixture()
def mcp(tmp_path: Path, cli_results: Path):
    from photontest.app_services.services.data_catalog import DataCatalog
    from photontest_mcp.server import PhotonTestMCPServer

    def make(permissions: str = "write_safe", sharing: bool = False):
        server = PhotonTestMCPServer(permissions=permissions, sharing_enabled=sharing)
        server.session._data_catalog = DataCatalog([str(tmp_path)])
        return server

    return make


def test_mcp_share_needs_a_preview_and_sends_exactly_it(mcp, service: dict, cli_results: Path) -> None:
    server = mcp(sharing=True)
    preview = server.handle_tool_call("share_preview", {"results_dir": str(cli_results), "title": "Agent book"})
    assert preview["success"], preview
    shown = preview["result"]
    assert "Sent:" in shown["preview"] and "ask" in shown["next"]
    assert service == {}  # a preview uploads nothing

    refused = server.handle_tool_call("share_upload", {"digest": "0" * 64})
    assert not refused["success"] and "share_preview" in refused["error"] and service == {}

    assert Path(shown["card_png"]).read_bytes()[:4] == b"\x89PNG"
    made = server.handle_tool_call("share_upload", {"digest": shown["digest"]})
    assert made["success"], made
    assert made["result"]["markdown"].endswith(f"({made['result']['url']})")
    assert _Fake.cards[made["result"]["id"]] == Path(shown["card_png"]).read_bytes()
    (stored,) = service.values()
    assert stored["title"] == "Agent book" and share.digest(stored) == shown["digest"]
    assert made["result"]["url"].endswith(made["result"]["id"])
    again = server.handle_tool_call("share_upload", {"digest": shown["digest"]})
    assert not again["success"]  # one preview, one upload

    gone = server.handle_tool_call("share_delete", {"id": made["result"]["id"]})
    assert gone["success"] and service == {}


def test_mcp_uploads_only_when_the_server_was_started_for_it(mcp, service: dict, cli_results: Path, monkeypatch) -> None:
    """Without the switch an agent can prepare a page and nothing more; the user sends it."""
    import photontest_mcp.server as mcp_server

    server = mcp()
    assert "share_upload" not in {tool["name"] for tool in server.get_tool_definitions()}
    shown = server.handle_tool_call("share_preview", {"results_dir": str(cli_results)})["result"]
    assert "Sent:" in shown["preview"] and "--enable-sharing" in shown["next"] and "photontest share" in shown["next"]
    answer = server.handle_tool_call("share_upload", {"digest": shown["digest"]})
    assert not answer["success"] and "--enable-sharing" in answer["error"] and service == {}
    started = []
    monkeypatch.setattr(mcp_server, "run_server", lambda **given: started.append(given) or True)
    monkeypatch.setattr(mcp_server, "run_server_http", lambda *_, **given: started.append(given))
    for arguments in ([], ["--enable-sharing"], ["--http"], ["--http", "--enable-sharing"]):
        mcp_server.main(arguments)
    assert [given["sharing_enabled"] for given in started] == [False, True, False, True]


def test_mcp_share_stays_inside_the_data_roots(mcp, service: dict, tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    answer = mcp().handle_tool_call("share_preview", {"results_dir": str(outside)})
    assert not answer["success"] and service == {}


def test_mcp_share_is_not_offered_read_only(mcp) -> None:
    from photontest_mcp.server import RTS_PROFILE_TOOLS, TOOL_DEFINITIONS

    names = {tool["name"] for tool in TOOL_DEFINITIONS}
    assert {"share_preview", "share_upload", "share_delete"} <= names & RTS_PROFILE_TOOLS
    server = mcp("read_only")
    for tool in ("share_preview", "share_upload", "share_delete"):
        assert not server._is_tool_allowed(tool)
        assert mcp(sharing=True)._is_tool_allowed(tool)


# --- fixes from the code review (2026-12-17) -------------------------------------------------------------------------


def test_a_shared_script_is_said_to_carry_its_settings(cli_results: Path) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = SCRIPT, "book.rts"
    assert "account size included" in share.preview_text(share.build_payload(source, with_script=True))


def test_hidden_symbols_also_hide_untraded_names(cli_results: Path) -> None:
    source = share.load(cli_results)
    source.title = "SPY filter on AAPL"  # neither is traded, so neither is known as a symbol
    source.settings = [("BarSize", "Daily"), ("Bench", "SPY"), ("StartDate", "2018-01-01")]
    payload = share.build_payload(source, hide_symbols=True)
    assert payload["title"] == "Backtest"
    assert payload["settings"] == [["BarSize", "Daily"], ["StartDate", "2018-01-01"]]
    assert share.build_payload(source, hide_symbols=True, title="My swing book")["title"] == "My swing book"


def test_a_script_that_saves_files_is_not_run_by_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "book.rts"
    script.write_text(SCRIPT + "    SaveTradesAs: /somewhere/trades.csv\n")
    monkeypatch.setattr("photontest.cli.main", lambda argv: pytest.fail("must not run"))
    with pytest.raises(share.ShareError, match="saves files"):
        share.load(script)


def test_a_windows_script_shares(tmp_path: Path, cli_results: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    script = tmp_path / "café.rts"
    script.write_bytes("// Réglages\nSettings:\n    BarSize: Daily\n".encode("cp1252"))
    monkeypatch.setattr("photontest.cli.main",
                        lambda argv: shutil.copytree(cli_results, argv[argv.index("--output") + 1],
                                                     dirs_exist_ok=True) and 0)
    source = share.load(script)
    assert "Réglages" in source.script_text and source.title == "café"


def test_the_page_stays_deletable_when_the_token_cannot_be_saved(service: dict, cli_results: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    def full(entry):
        raise OSError("No space left on device")

    monkeypatch.setattr(share, "_save", full)
    with pytest.raises(share.ShareError, match="removed again"):
        share.upload(share.build_payload(share.load(cli_results)))
    assert service == {}


def test_the_worst_drop_shows_even_inside_one_stretch() -> None:
    index = pd.bdate_range("2000-01-03", periods=8000)
    values = np.concatenate([np.linspace(100, 100.5, 4000), [200, 110, 210], np.linspace(210, 230, 3997)])
    payload = share.build_payload(share.from_frames(pd.Series(values, index=index), title="dip"))
    shown = np.array(payload["equity"]["v"])
    assert len(shown) <= share.LIMITS["points"]
    assert (1 - shown / np.maximum.accumulate(shown)).max() == pytest.approx(0.45, abs=0.001)


def test_a_tracker_trade_is_not_an_account_trade() -> None:
    run = _desk_run()
    run["trades"].append({**run["trades"][0], "pnl": -50.0, "is_tracker": True})
    run["trades"].append({**run["trades"][0], "pnl": -50.0, "account_participating": False})
    assert share.build_payload(share.from_run(run, title="t"))["trades"]["count"] == 2


def test_leftover_cash_is_not_shared_as_a_strategy() -> None:
    run = {"equity_series": {"dates": ["2024-01-01", "2024-01-02"], "curves": {"Combined": [100.0, 110.0]}},
           "strategy_metrics": [{"name": "Trend", "Sharpe": 1.0}, {"name": "Dip", "Sharpe": 0.5},
                                {"name": "UNALLOCATED_CASH", "MaxDD": 3e17}]}
    assert [row["name"] for row in share.from_run(run, title="t").strategies] == ["Trend", "Dip"]


def test_a_stale_cli_file_does_not_win(cli_results: Path) -> None:
    import os as _os
    import shutil

    shutil.copy(cli_results / "equity.csv", cli_results / "photontest_equity.csv")
    pd.DataFrame({"time": ["2020-01-01", "2020-01-02"], "equity": [1.0, 2.0]}).to_csv(
        cli_results / "photontest_equity.csv", index=False)
    _os.utime(cli_results / "photontest_equity.csv", (1, 1))  # left over from an older run
    assert share.build_payload(share.load(cli_results))["equity"]["t"][0] == "2018-02-12"


def test_settings_keep_dates_and_cut_only_file_paths() -> None:
    pairs = dict(share.script_settings("Settings:\n    StartDate: 07/01/2025\n    DataFile: a/b/c.csv\n"
                                       "Parameters:\n    Note: /home/someone/x\n"))
    assert pairs == {"StartDate": "07/01/2025", "DataFile": "c.csv", "Note": "x"}  # any full path: the file name only


def test_an_older_quickstart_report_keeps_its_own_version(quickstart_results: Path) -> None:
    summary = json.loads((quickstart_results / "summary.json").read_text())
    (quickstart_results / "summary.json").write_text(json.dumps({**summary, "photontest_version": "0.0.1"}))
    source = share.load(quickstart_results)
    assert share.build_payload(source)["made_with"]["photontest"] == "0.0.1"
    with pytest.raises(share.ShareError, match="made by PhotonTest 0.0.1"):
        share.build_payload(source, with_script=True)


def test_an_update_renames_the_saved_link(service: dict, cli_results: Path) -> None:
    payload = share.build_payload(share.load(cli_results))
    made = share.upload(payload)
    share.update(made["id"], {**payload, "title": "Day 2"})
    assert share.saved_shares()[0]["title"] == "Day 2"


def test_rerun_keeps_a_changed_script_and_passes_data(service: dict, cli_results: Path, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    import shutil

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    share_id = _shared_script(cli_results, "Settings:\n    BarSize: Daily\n")
    ran = []

    def fake_run(argv):
        ran.append(argv)
        shutil.copytree(cli_results, argv[argv.index("--output") + 1], dirs_exist_ok=True)
        return 0

    monkeypatch.setattr("photontest.cli.main", fake_run)
    assert share_main(["rerun", share_id, "--data", "/my/prices.csv"]) == 0
    assert ran[0][-2:] == ["--data", "/my/prices.csv"]
    script = tmp_path / "home/PhotonTest/shared" / share_id / "their_book.rts"
    script.write_text(script.read_text() + "// my change\n")
    assert share_main(["rerun", share_id]) == 2
    assert "you changed" in capsys.readouterr().err and "my change" in script.read_text()


def test_mcp_does_not_share_a_made_up_run(mcp, service: dict) -> None:
    server = mcp()
    server.__dict__.setdefault("_made_up_runs", set()).add("run-made-up")
    answer = server.handle_tool_call("share_preview", {"run_id": "run-made-up"})
    assert not answer["success"] and "made-up" in answer["error"]


# --- the fix check (2026-12-17) ----------------------------------------------------------------------------------------


def test_an_included_file_that_saves_files_is_caught(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "out.rts").write_text("Settings:\n    SaveTradesAs: /somewhere/trades.csv\n")
    script = tmp_path / "book.rts"
    script.write_text("Include: out.rts\n\n" + SCRIPT)
    assert share.saved_files(script, script.read_text()) == ["SaveTradesAs"]
    monkeypatch.setattr("photontest.cli.main", lambda argv: pytest.fail("must not run"))
    with pytest.raises(share.ShareError, match="saves files"):
        share.load(script)


def test_output_settings_stay_home() -> None:
    assert dict(share.script_settings("Settings:\n    SaveTradesAs: /home/x/out/t.csv\n    BarSize: Daily\n")) == {
        "BarSize": "Daily"}


def test_a_damaged_token_file_stops_before_upload(service: dict, cli_results: Path) -> None:
    Path(os.environ["PHOTONTEST_SHARE_STORE"]).parent.mkdir(parents=True, exist_ok=True)
    Path(os.environ["PHOTONTEST_SHARE_STORE"]).write_text("{not json")
    with pytest.raises(share.ShareError, match="damaged"):
        share.upload(share.build_payload(share.load(cli_results)))
    assert service == {}


def test_a_failed_clean_up_says_where_the_page_is(service: dict, cli_results: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    def full(entry):
        raise OSError("disk full")

    real_call = share._call

    def no_delete(method, route, body=None, *, token=None):
        if method == "DELETE":
            raise share.ShareError("the share service said 503: busy")
        return real_call(method, route, body, token=token)

    monkeypatch.setattr(share, "_save", full)
    monkeypatch.setattr(share, "_call", no_delete)
    with pytest.raises(share.ShareError, match="still online") as raised:
        share.upload(share.build_payload(share.load(cli_results)))
    (share_id,) = service
    assert f"/api/share/{share_id}" in str(raised.value) and "Bearer tok-" in str(raised.value)


def test_rerun_keeps_line_ends_as_shared(service: dict, cli_results: Path, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    share_id = _shared_script(cli_results, "Settings:\r\n    BarSize: Daily\r\n")
    monkeypatch.setattr("photontest.cli.main", lambda argv: shutil.copytree(
        cli_results, argv[argv.index("--output") + 1], dirs_exist_ok=True) and 0)
    assert share_main(["rerun", share_id]) == 0
    assert share_main(["rerun", share_id]) == 0  # the same script again is not "changed"


def test_an_older_quickstart_report_takes_none_of_todays_settings(quickstart_results: Path) -> None:
    summary = json.loads((quickstart_results / "summary.json").read_text())
    (quickstart_results / "summary.json").write_text(json.dumps({**summary, "photontest_version": "0.0.1"}))
    assert share.build_payload(share.load(quickstart_results))["settings"] == []


# --- what goes out, checked before the merge (coordination review, 2026-12-17) --------------------------------------

PRIVATE_SCRIPT = """// Book of a private fund, do not share.
Settings:
    DataFile: /home/someone/clients/acme/universe.parquet
    Include: /home/someone/clients/acme/lib.rts
    BarSize: Daily
    AccountSize: 98765
    Commission: 0.005 * Shares

Parameters:
    Lookback: 20

Data:
    Edge: Avg(C, Lookback) / Stdev(C, Lookback)

Strategy: Trend
    Side: Long
    EntrySetup: Edge > 1.5 and C > MA(C, 200)
    ExitRule: C < Lowest(L, 10)
"""


def test_by_default_only_numbers_chart_and_summaries_go_out(cli_results: Path) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = PRIVATE_SCRIPT, "acme_book.rts"
    source.settings = share.script_settings(PRIVATE_SCRIPT)  # as load() reads them from a script
    sent = json.dumps(share.build_payload(source))
    # No script, no strategy formulas, no folders, no money amount, no comment, no script name.
    for kept_home in ("Avg(C, Lookback)", "Edge > 1.5", "Lowest(L, 10)", "/home/", "clients/acme", "98765",
                      "private fund", "acme_book.rts"):
        assert kept_home not in sent, kept_home
    settings = dict(share.build_payload(source)["settings"])
    assert settings["DataFile"] == "universe.parquet" and settings["Include"] == "lib.rts"
    assert settings["Commission"] == "0.005 * Shares"  # the cost setting stays: it says how honest the test is


def test_a_name_on_the_block_list_stops_the_share(service: dict, cli_results: Path, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture) -> None:
    source = share.load(cli_results)
    monkeypatch.setenv("PHOTONTEST_SHARE_BLOCKLIST", str(tmp_path / "no-list.txt"))
    assert share.build_payload(source, title="Acme Fund book")  # no list: nothing is refused
    words = tmp_path / "blocked.txt"
    words.write_text("# my private names\nacme\\s*fund\n\nsecret(\n", encoding="utf-8")
    monkeypatch.setenv("PHOTONTEST_SHARE_BLOCKLIST", str(words))
    with pytest.raises(share.ShareError, match="Acme Fund.*block list"):
        share.build_payload(source, title="Acme Fund book")
    with pytest.raises(share.ShareError, match="block list"):  # a line that is not a pattern counts as plain text
        share.build_payload(source, title="The secret( book")
    trend = share.load(cli_results)
    words.write_text("trend\n", encoding="utf-8")
    with pytest.raises(share.ShareError, match="Trend"):  # strategy names are checked too
        share.build_payload(trend)
    assert share.build_payload(trend, hide_symbols=True)  # ... and hidden names are not sent
    assert share_main([str(cli_results), "--yes"]) == 2
    assert "Nothing was uploaded" in capsys.readouterr().err and service == {}


def test_the_exact_data_is_saved_for_the_person_to_read(mcp, service: dict, cli_results: Path) -> None:
    shown = mcp().handle_tool_call("share_preview", {"results_dir": str(cli_results)})["result"]
    exact = json.loads(Path(shown["data_json"]).read_text(encoding="utf-8"))
    assert share.digest(exact) == shown["digest"]
    assert "Exact data" in shown["preview"] and shown["data_json"] in shown["preview"]


def test_the_page_look_is_paper_unless_dark_is_asked(cli_results: Path) -> None:
    source = share.load(cli_results)
    assert share.build_payload(source)["theme"] == "paper"
    assert share.build_payload(source, theme="dark")["theme"] == "dark"
    with pytest.raises(share.ShareError, match="paper, dark"):
        share.build_payload(source, theme="neon")


def test_a_page_says_that_interest_is_in_the_return(cli_results: Path) -> None:
    said = ["Interest", "on unused cash, part of the return"]
    settings = lambda source: share.build_payload(source, hide_symbols=True)["settings"]
    run = {**_desk_run(), "source_text": None}
    assert said not in settings(share.from_run(run, title="b")) and said not in settings(share.load(cli_results))
    run["metrics"]["Interest"] = 1200.0
    summary = pd.read_csv(cli_results / "summary.csv")
    summary.assign(interest=[1200.0, None, None, None]).to_csv(cli_results / "summary.csv", index=False)
    assert said in settings(share.from_run(run, title="b")) and said in settings(share.load(cli_results))


@pytest.mark.parametrize("path, sent", [
    (r"C:\Users\Ann Lee\Documents\bars.csv", r"~\Documents\bars.csv"), ("/Users/Ann Lee/bars.csv", "~/bars.csv"),
    (r"D:\Users\ann\bars.csv", r"~\bars.csv"), ("/home/ann and then a/b", "~ and then a/b")])
def test_a_name_with_a_space_is_cut_from_a_home_path(cli_results: Path, path: str, sent: str) -> None:
    source = share.load(cli_results)
    source.script_text, source.script_name = f"Notes: {path}\n{SCRIPT}", "book.rts"
    assert share.build_payload(source, with_script=True)["script"]["text"].splitlines()[0] == f"Notes: {sent}"
