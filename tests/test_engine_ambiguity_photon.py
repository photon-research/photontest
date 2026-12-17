from __future__ import annotations

import pytest

from photontest.engine.exits import can_same_bar_exit_after_intrabar_entry, resolve_ambiguity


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


def test_same_bar_entry_exit_matrix_of_cases():
    assert can_same_bar_exit_after_intrabar_entry("limit", "stop", "default") is True
    assert can_same_bar_exit_after_intrabar_entry("stop", "limit", "default") is True
    assert can_same_bar_exit_after_intrabar_entry("limit", "limit", "default") is False
    assert (
        can_same_bar_exit_after_intrabar_entry(
            "limit",
            "limit",
            "default",
            side=1,
            open_price=100,
            close_price=106,
        )
        is True
    )
    assert (
        can_same_bar_exit_after_intrabar_entry(
            "limit",
            "limit",
            "default",
            side=1,
            open_price=100,
            close_price=94,
        )
        is False
    )
    assert (
        can_same_bar_exit_after_intrabar_entry(
            "limit",
            "limit",
            "default",
            side=-1,
            open_price=100,
            close_price=94,
        )
        is True
    )
    assert (
        can_same_bar_exit_after_intrabar_entry(
            "limit",
            "limit",
            "default",
            side=-1,
            open_price=100,
            close_price=106,
        )
        is False
    )
    assert can_same_bar_exit_after_intrabar_entry("limit", "limit", "target") is True
    # Native RealTest probes show a more nuanced stop->stop Default truth
    # table. Keep the legacy helper conservative until that semantic is split
    # behind a safe gate and validated against the current-best crypto book context.
    assert can_same_bar_exit_after_intrabar_entry("stop", "stop", "default") is False
    assert can_same_bar_exit_after_intrabar_entry("stop", "stop", "stop") is True
    assert can_same_bar_exit_after_intrabar_entry("market", "stop", "default") is False


@pytest.mark.parametrize(
    ("side", "open_", "close", "expected"),
    [
        (1, 100, 94, True),
        (1, 100, 106, False),
        (-1, 100, 106, True),
        (-1, 100, 94, False),
        (1, 100, 100, False),
    ],
)
def test_same_bar_stop_entry_stop_exit_default_bar_shape_gate(
    side: int,
    open_: float,
    close: float,
    expected: bool,
) -> None:
    assert (
        can_same_bar_exit_after_intrabar_entry(
            "stop",
            "stop",
            "default",
            side=side,
            open_price=open_,
            close_price=close,
            stop_stop_default_bar_shape=True,
        )
        is expected
    )
