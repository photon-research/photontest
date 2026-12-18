"""`photontest share`: share a backtest by link, and manage the links this computer made."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from photontest import share

_ACTIONS = {"update", "delete", "list", "rerun"}


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", help="a results folder (from photontest -test --output or photontest quickstart), "
                                     "or an .rts script, which is run first on the Rust core")
    parser.add_argument("--with-script", action="store_true",
                        help="also share the script, so others can run it (an .rts PATH, or the quickstart folder)")
    parser.add_argument("--hide-symbols", action="store_true",
                        help="leave every symbol name out of the page")
    parser.add_argument("--public", action="store_true",
                        help="let search engines list the page (default: only people with the link see it)")
    parser.add_argument("--title", help="the page title (default: the book or script name)")
    parser.add_argument("--theme", choices=("paper", "dark"), default="paper",
                        help="the page look: paper, as photonresearch.dev (default), or dark")
    parser.add_argument("--yes", action="store_true", help="upload without asking")
    parser.add_argument("--dry-run", action="store_true", help="show what would go out and stop")
    parser.add_argument("--json", action="store_true", help="print the preview or the result as JSON")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="for an .rts PATH: bind a source path to a local file; may be repeated")
    parser.add_argument("--data", help="for an .rts PATH: the dataset for a script without Import")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args and args[0] in _ACTIONS else "create"
    if action == "list":
        return _list(args[1:])
    if action == "delete":
        return _delete(args[1:])
    if action == "rerun":
        from photontest.share_rerun import main as rerun_main

        return rerun_main(args[1:])
    parser = argparse.ArgumentParser(
        prog="photontest share" + (" update" if action == "update" else ""),
        description=("Replace the data of a page you shared (same link): a re-share, or a paper or live book's new "
                     "day." if action == "update" else
                     "Share a backtest by link. Shows exactly what goes out and asks before anything is uploaded. "
                     "The page lives at photonresearch.dev/r/<id>; only people with the link see it unless --public."),
        epilog="Also: photontest share update ID PATH, photontest share delete ID, photontest share list, "
               "photontest share rerun ID (run a shared script here). Not investment advice.",
    )
    if action == "update":
        parser.add_argument("id", help="the id of a link this computer made (photontest share list)")
        args = args[1:]
    _options(parser)
    parsed = parser.parse_args(args)
    try:
        source = share.load(parsed.path, bind=parsed.bind, data=parsed.data)
        payload = share.build_payload(source, with_script=parsed.with_script, hide_symbols=parsed.hide_symbols,
                                      theme=parsed.theme,
                                      public=parsed.public, title=parsed.title)
    except share.ShareError as error:
        print(f"error: {error}. Nothing was uploaded.", file=sys.stderr)
        return 2
    card = share.make_card(payload)
    picture = share.save_card(payload, card) if card else None
    preview = share.preview_text(payload) + f"\nExact data that goes out: {share.save_data(payload)}" + (
        f"\nLink picture (what chat apps and X show): {picture}" if picture
        else "\nNo link picture (chat apps show the PhotonTest card instead): python -m pip install "
             "\"photontest[share]\" (or pillow) adds one.")
    if parsed.dry_run:
        if parsed.json:
            print(json.dumps({"preview": preview, "digest": share.digest(payload),
                              "card": str(picture) if picture else None, "payload": payload}, indent=2))
        else:
            print(preview)
        return 0
    if not parsed.yes:
        if not sys.stdin.isatty():
            print(preview, file=sys.stderr)
            print("error: no terminal to ask at. Nothing was uploaded: run with --dry-run to see what goes out, then "
                  "--yes to upload.", file=sys.stderr)
            return 2
        print(preview)
        if input("Upload? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("Nothing was uploaded.")
            return 1
    try:
        made = share.update(parsed.id, payload, card) if action == "update" else share.upload(payload, card)
    except share.ShareError as error:
        print(f"error: {error}. Nothing was uploaded.", file=sys.stderr)
        return 2
    if parsed.json:
        print(json.dumps({"id": made["id"], "url": made["url"], "markdown": share.badge_markdown(made["url"]),
                          "delete": f"photontest share delete {made['id']}"}, indent=2))
        return 0
    print(f"{'Updated' if action == 'update' else 'Shared'}: {made['url']}")
    print("  Anyone with the link can see it; " + ("search engines may list it." if payload["public"]
                                                     else "we ask search engines to leave it out."))
    print(f"  Delete it any time: photontest share delete {made['id']}")
    print(f"  Badge for a README or a post: {share.badge_markdown(made['url'])}")
    return 0


def _list(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="photontest share list", description="The links this computer made.")
    parser.add_argument("--json", action="store_true", help="print the list as JSON (without the tokens)")
    parsed = parser.parse_args(list(argv))
    entries = [{key: entry.get(key, "") for key in ("id", "url", "title")} for entry in share.saved_shares()]
    if parsed.json:
        print(json.dumps(entries, indent=2))
    elif not entries:
        print("No shared links on this computer.")
    for entry in entries if not parsed.json else ():
        print(f"{entry['id']}  {entry['url']}  {entry['title']}")
    return 0


def _delete(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="photontest share delete",
                                     description="Delete a page this computer shared. The link stops working.")
    parser.add_argument("id")
    parsed = parser.parse_args(list(argv))
    try:
        share.delete(parsed.id)
    except share.ShareError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"Deleted {parsed.id}.")
    return 0
