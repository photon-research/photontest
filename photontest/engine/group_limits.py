"""The names of a StatsGroup's limits, and the limits that the Python engine would not keep."""
from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from photontest.engine.options import resolved_selector
from photontest.engine.types import RT_BOUNDED_GROUP_CAP_FIELDS, RT_GROUP_CAP_FIELDS

#: Every spelling of a limit, without its underscores, and the name the engines use.
CAP_ALIASES = {
    **{name.replace("_", ""): name for name in (*RT_GROUP_CAP_FIELDS, *RT_BOUNDED_GROUP_CAP_FIELDS)},
    "maxnewpos": "max_new_positions", "maxlonginv": "max_long_invested", "maxshortinv": "max_short_invested",
    "maxlongexp": "max_long_exposure", "maxshortexp": "max_short_exposure", "minnetexp": "min_net_exposure",
    "maxnetexp": "max_net_exposure", "maxexposure": "max_gross_exposure", "maxgrossexp": "max_gross_exposure",
    "maxnetinv": "max_net_invested", "minnetinv": "min_net_invested", "maxnewexp": "max_new_exposure",
    "maxnewinv": "max_new_invested", "maxsymexp": "max_symbol_exposure", "maxcatexp": "max_category_exposure",
    "maxcatinv": "max_category_invested",
}
CATEGORY_ALIASES = frozenset({"maxsamecat", "maxsamecategory"})
_FILL_CAPS = frozenset({"maxfillexp", "maxfillexposure", "fillshrink"})  # the compiler refuses them with its own words
_EXACT_KEYS = frozenset({"name", "id", "strategies", "members", "max_same_symbol", "max_entries"})


def unkept_group_limits(strategies: Sequence[Any], options: Mapping[str, Any] | None) -> tuple[str, ...]:
    """What ``stats_groups`` asks for and the Python engine would leave out, one sentence each: a name it does not know, and the
    limits on ordinary entries that only the RealTest selector reads. A target strategy keeps its limits with every selector."""
    options = options or {}
    groups = options.get("stats_groups") or {}
    if isinstance(groups, (list, tuple)):
        groups = {str(group.get("name", group.get("id", index))): group for index, group in enumerate(groups)
                  if isinstance(group, Mapping)}
    if not isinstance(groups, Mapping):
        return ()
    selector = resolved_selector(options)
    ordinary = {str(getattr(item, "name", "")) for item in strategies if getattr(item, "position_mode", "orders") != "target"}
    trackers = {str(getattr(item, "name", "")) for item in strategies if getattr(item, "is_tracker", False)}  # "ALL" leaves them out
    said = []
    for name, group in groups.items():
        if not isinstance(group, Mapping):
            continue
        given, limits = {key: value for key, value in group.items() if value is not None}, []
        for key, value in given.items():
            plain = str(key).lower().replace("_", "")
            if CAP_ALIASES.get(plain) in RT_GROUP_CAP_FIELDS:
                if not (isinstance(value, float) and math.isinf(value)):
                    limits.append(CAP_ALIASES[plain])
            elif plain not in CAP_ALIASES and plain not in CATEGORY_ALIASES | _FILL_CAPS and key not in _EXACT_KEYS:
                known = {**CAP_ALIASES, "maxsamesymbol": "max_same_symbol", "maxsamesym": "max_same_symbol",
                         "maxsamecategory": "max_same_category", "maxentries": "max_entries"}
                near = difflib.get_close_matches(plain, known, 1)
                said.append(f"stats group {str(name)!r} has no setting {str(key)!r}"
                            + (f". Did you mean {known[near[0]]!r}?" if near else ""))
        members = given.get("strategies", given.get("members"))
        members = [members] if isinstance(members, str) else list(members or ())
        everybody = any(str(member).strip().upper() in {"ALL", "*"} for member in members)
        if limits and selector != "realtest" and (ordinary - trackers if everybody else ordinary & {str(member) for member in members}):
            said.append(f"stats group {str(name)!r}: the Python engine keeps {', '.join(limits)} only with "
                        f"selector_mode='realtest', and this run has {selector!r}")
    return tuple(said)
