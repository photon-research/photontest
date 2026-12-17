"""3.7 (reframed): import RealTest `Parameters:` value-lists to their single-run default.

RealTest declares optimizable parameters in a `Parameters:` section (guide §17.15.8) as a value
LIST — a single number, a loop ("from A to B step S" / "mult M"), or a comma list — with an optional
`def D` (default) and `round R` clause. For a single (non-optimized) run the value is `def` if
present, else the first number. (`Param(name, default, …)` as a *function* is NOT RealTest syntax —
that is an AmiBroker idiom — so the original plan item was reframed to the real mechanism.) The
optimizer sweep is out of scope; we resolve the default so a parameterized script imports and runs.
"""
from __future__ import annotations

import pytest

from photontest.rts_import import (
    _convert_parameters,
    _parse_rt_parameter_values,
    import_rts,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("14", 14),
        ("14.5", 14.5),
        ("from 5 to 50 step 5", 5),                      # loop → first value
        ("from 5 to 50 step 5 def 20", 20),              # def clause wins
        ("from 5 to 200 mult 1.1", 5),                   # mult loop → first value
        ("10, 20, 30", 10),                              # comma list → first
        ("10, 20, 30 def 20", 20),                       # list with def
        ("from 5 to 50 step 5 def 20 round 1", 20),      # round clause ignored for default
    ],
)
def test_resolve_rt_parameter_default(raw, expected):
    assert _parse_rt_parameter_values(raw, expand=False)[1] == expected


@pytest.mark.parametrize("raw", ["hello", "", "1; 2; 3"])
def test_non_numeric_parameter_is_refused(raw):
    # Native refuses these ("parameter value definition syntax error"); so do import and Optimize.
    with pytest.raises(ValueError, match="Parameters"):
        _convert_parameters({"X": raw})


def test_convert_parameters_resolves_value_lists():
    out = _convert_parameters(
        {"RsiLen": "from 5 to 50 step 5 def 20", "Threshold": "14", "Choices": "10, 20, 30"}
    )
    assert out == {"RsiLen": 20, "Threshold": 14, "Choices": 10}


def test_import_rts_resolves_parameter_defaults(tmp_path):
    rts = tmp_path / "p.rts"
    rts.write_text(
        "Parameters:\n"
        "    RsiLen: from 5 to 50 step 5 def 20\n"
        "    Threshold: 14\n"
        "\n"
        "Strategy: s\n"
        "    Side: Long\n"
        "    EntrySetup: C > 0\n"
        "    ExitRule: BarsHeld >= Threshold\n"
        "    MaxPositions: 2\n"
        "    QtyType: Percent\n"
        "    Quantity: 10\n",
        encoding="utf-8",
    )
    cfg, _notes = import_rts(rts)
    assert cfg["parameters"]["RsiLen"] == 20    # resolved to the def clause, not left as a string
    assert cfg["parameters"]["Threshold"] == 14
