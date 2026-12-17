"""RealTest `Symbol = "AAAUSDT"`: text naming a symbol matches that symbol, as `$AAAUSDT` does, on the Daily and the
hourly clock alike and on both cores (before 2026-11-26 the Python engine answered false on Daily and refused it
hourly). Text that names no symbol never matches."""
import pytest

from tests.test_rust_length_checks import _script, _trades

_DAILY = "If(IsExit, Sum(Extern(~Daily, k), BarsHeld), 0)"


@pytest.mark.parametrize("formula, costs", [
    ('If(Symbol = "AAAUSDT", 0.5, 0.25)', {"AAAUSDT": 2.5, "LATEUSDT": 1.25}),
    ('If("lateusdt" = Symbol, 0.5, 0.25)', {"AAAUSDT": 1.25, "LATEUSDT": 2.5}),
    ('If(Symbol <> "AAAUSDT", 0.5, 0.25)', {"AAAUSDT": 1.25, "LATEUSDT": 2.5}),
    ('If(Symbol = "NOSUCH", 0.5, 0.25)', {"AAAUSDT": 1.25, "LATEUSDT": 1.25}),
])
@pytest.mark.parametrize("clock", ["daily", "hourly"])
@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_symbol_equals_text_on_every_clock(tmp_path, formula, costs, clock, core):
    # LATEUSDT lists late and NEWUSDT has five bars (_script): the comparison holds on a late listing too
    if clock == "daily":
        path = _script(tmp_path, [f"k: {formula}"], _DAILY)
    else:
        path = _script(tmp_path, ["k: 0"], "If(IsExit, Sum(kb, BarsHeld), 0)", extra="")
        path.write_text(path.read_text().replace("Library:\n", f"Library:\n    kb: {formula}\n"))
    trades = _trades(path, core)
    assert {symbol: cost for symbol, _, _, cost in trades} == costs
