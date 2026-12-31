"""MCP tools for PhotonLive Pro: the functions of ``photontest_agent.live``, under the same names."""
from photontest.local_security import resolve_within_roots

_SCRIPT = {"type": "string", "description": "The script's name, a start of it, or its ID, as live_status shows them, e.g. trend_200_days"}
_CONFIRM = {"type": "boolean", "default": False, "description": "false: only show what would happen. true: do it, after the user's clear yes"}
_DAY = "a day as YYYY-MM-DD"


def _tool(name, description, required=(), **properties):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)}}


_READ = [
    _tool("live_status", "The accounts (paper and real) and every script that trades: how it is in one sentence, what the user has to do, "
                         "what comes next, its money and what it holds."),
    _tool("live_orders", "The next orders of a script and why; with symbol also why that one is not bought. Sends nothing.", ["script"],
          script=_SCRIPT, symbol={"type": "string", "description": "Also say why this symbol is not bought, e.g. SPY"}),
    _tool("live_day", "One day of a script in money, beside its test, with what made the gap, and both sums since the start.", ["script"],
          script=_SCRIPT, date={"type": "string", "description": f"The day, {_DAY}; the newest one when left out"}),
    _tool("live_trades", "The strategy trades of a script, the newest ones; trades still open come last.", ["script"], script=_SCRIPT,
          start={"type": "string", "description": f"Only trades closed from {_DAY}"},
          end={"type": "string", "description": f"Only trades up to {_DAY}"},
          limit={"type": "integer", "minimum": 1, "default": 50, "description": "How many trades to return, e.g. 50"}),
]
_ACT = [
    _tool("live_trade", "Start a tested script on a paper account, or change the one that runs. Two steps: without digest nothing "
                        "changes and the answer shows what it may buy, when the first orders come, the money and a digest. Show that to "
                        "the user and ask. After a clear yes, call it again with the same arguments and the digest. Real money: a "
                        "person does it.", ["script"],
          script={"type": "string", "description": "An .rts script inside the data roots; with text, the name it gets"},
          text={"type": "string", "description": "The script's text, in place of the file"},
          account={"type": "string", "description": "Which paper account, as live_status names it; needed only when there are several"},
          money={"type": "number", "description": "How much money the script gets, in the account's currency, e.g. 5000"},
          digest={"type": "string", "description": "From the first call: start or change exactly what that answer showed"}),
    _tool("live_pause", "Pause a script: it decides nothing new and keeps its shares. The first call says what may be sold to protect it; "
                        "confirm=true pauses it. Also for real money.", ["script"], script=_SCRIPT, confirm=_CONFIRM),
    _tool("live_resume", "Let a paused paper script go on. Ask the user first.", ["script"], script=_SCRIPT),
    _tool("live_stop", "End a paper script. The first call shows what would be sold and when; confirm=true sells it, ends the script and "
                       "frees its money.", ["script"], script=_SCRIPT, confirm=_CONFIRM),
    _tool("live_money", "Set how much money a paper script has. Ask the user first.", ["script", "money"], script=_SCRIPT,
          money={"type": ["number", "string"], "description": "The new amount in all, e.g. 8000, or \"all\" for all that is free"}),
]
# The codes behind the sentences, for books a person set up in a configuration file; --profile full only.
_BOOKS = [
    _tool("live_get_deployment_runs", "The newest events of one script or configured book, each with its reason codes.", ["deployment_id"],
          deployment_id={"type": "string", "description": "An ID from live_status"},
          n={"type": "integer", "default": 10, "description": "How many events to return, e.g. 10"}),
]
DEFINITIONS = _READ + _ACT + _BOOKS
ACTING_TOOLS = frozenset(tool["name"] for tool in _ACT)
SCRIPT_LIVE_TOOLS = frozenset(tool["name"] for tool in _READ + _ACT)
LIVE_TOOLS = frozenset(tool["name"] for tool in DEFINITIONS)


def live_tool(name, args, roots, live_mutations_enabled):
    from photontest_agent import live

    args = {key: value for key, value in args.items() if value is not None}
    if name in ACTING_TOOLS:
        args["live_mutations_enabled"] = live_mutations_enabled
    if name == "live_trade" and live_mutations_enabled:
        from photontest_mcp.script_tools import check_script_names
        given = args.get("text")
        file = args["script"] if given is None or "/" in args["script"] else f"{roots[0]}/{args['script'].removesuffix('.rts')}.rts"
        args["script"] = resolve_within_roots(file, roots)
        check_script_names(args["script"], given, roots)
    return getattr(live, name)(**args)
