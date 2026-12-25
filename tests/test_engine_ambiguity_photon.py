from __future__ import annotations

import pytest

from photontest.engine.exits import reached_after_entry, resolve_ambiguity


def test_ambiguity_stop_mode_prefers_stop():
    px, kind = resolve_ambiguity(side=1, o=100, h=110, l=90, c=101, stop_px=95, limit_px=108, mode="stop")
    assert kind == "stop"
    assert px == 95


def test_ambiguity_target_mode_prefers_limit():
    px, kind = resolve_ambiguity(side=1, o=100, h=110, l=90, c=101, stop_px=95, limit_px=108, mode="target")
    assert kind == "limit"
    assert px == 108


def test_ambiguity_neither_mode_skips_exit():
    px, kind = resolve_ambiguity(side=1, o=100, h=110, l=90, c=101, stop_px=95, limit_px=108, mode="neither")
    assert px is None
    assert kind is None


@pytest.mark.parametrize(
    ("side", "open_", "close", "stop_px", "limit_px", "expected_px", "expected_kind"),
    [
        (1, 100, 106, 95, 105, 95, "stop"),
        (1, 100, 94, 95, 105, 105, "limit"),
        (-1, 100, 106, 105, 95, 95, "limit"),
        (-1, 100, 94, 105, 95, 105, "stop"),
    ],
)
def test_ambiguity_default_uses_bar_shape_for_long_and_short(
    side: int,
    open_: float,
    close: float,
    stop_px: float,
    limit_px: float,
    expected_px: float,
    expected_kind: str,
) -> None:
    px, kind = resolve_ambiguity(
        side=side,
        o=open_,
        h=112,
        l=88,
        c=close,
        stop_px=stop_px,
        limit_px=limit_px,
        mode="default",
    )
    assert kind == expected_kind
    assert px == expected_px


def test_ambiguity_default_doji_takes_the_stop():
    # RealTest leaves the position open on a doji (native 02f044c1); PhotonTest takes the stop (Wave Q8).
    px, kind = resolve_ambiguity(
        side=1,
        o=100,
        h=112,
        l=88,
        c=100,
        stop_px=95,
        limit_px=105,
        mode="default",
    )
    assert (px, kind) == (95, "stop")


def test_ambiguity_default_matches_explicit_default_spelling():
    implicit_px, implicit_kind = resolve_ambiguity(
        side=1,
        o=100,
        h=112,
        l=88,
        c=106,
        stop_px=95,
        limit_px=105,
        mode="default",
    )
    explicit_px, explicit_kind = resolve_ambiguity(
        side=1,
        o=100,
        h=112,
        l=88,
        c=106,
        stop_px=95,
        limit_px=105,
        mode="Default",
    )
    assert (explicit_px, explicit_kind) == (implicit_px, implicit_kind)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("entry,exit_,mode,rising,falling,doji", [
    # the level the order was moving towards is always after the entry
    ("limit", "stop", "default", True, True, True), ("stop", "limit", "neither", True, True, True),
    # the other one: Default follows the shape, a doji counts the stop only
    ("limit", "limit", "default", True, False, False), ("stop", "stop", "default", False, True, True),
    ("limit", "limit", "target", True, True, True), ("stop", "stop", "target", False, False, False),
    ("limit", "limit", "stop", False, False, False), ("stop", "stop", "stop", True, True, True),
    ("limit", "limit", "neither", False, False, False), ("stop", "stop", "neither", False, False, False),
])
def test_a_touched_level_counts_when_it_was_reached_after_the_entry(entry, exit_, mode, rising, falling, doji, side):
    level = 100 + side * (3 if exit_ == "limit" else -3)
    for move, expected in ((1, rising), (-1, falling), (0, doji)):
        assert reached_after_entry(entry, exit_, level, mode, side=side, entry_price=100., open_price=100.,
                                   close_price=100. + side * move) is expected, move
    # a close at or beyond the level is after the entry too, whatever the mode; an unknown close proves nothing
    assert reached_after_entry(entry, exit_, level, mode, side=side, entry_price=100., open_price=100., close_price=level)
    if entry == exit_ and mode in {"default", "neither"}:
        assert not reached_after_entry(entry, exit_, level, mode, side=side, entry_price=100., open_price=100., close_price=float("nan"))
