"""Weights books with a whole script as a part, on the shipped demo data, for the reference pack
(``photontest reference check``).

``TWIN_BOOK``: the script ``data/script_part_cross.rts`` as the only part, so the book trades like the script
alone. ``BLEND_BOOK``: the same script at half weight beside a close-to-close leaf, with an interval cap. A teaching
example on made-up data, not a recommended strategy.
"""
from __future__ import annotations

from pathlib import Path

from photontest import tree as t
from photontest.examples.weight_book import above_average

CROSS = str(Path(__file__).resolve().with_name("data") / "script_part_cross.rts")

TWIN_BOOK = t.column(t.book(t.script("Twin", CROSS)))

BLEND_BOOK = t.column(t.book(
    t.node("trend", t.leaf(above_average, warmup=3, length=3), slot="close_to_close"),
    t.script("Swing", CROSS, weight=0.5),
    event_overlays=[t.interval_cap(overnight=0.6, day=0.7)],
))
