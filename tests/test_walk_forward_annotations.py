import typing

from photontest.research import walk_forward


def test_wfo_window_from_receipt_type_hints_resolve():
    assert typing.get_type_hints(walk_forward.wfo_window_from_receipt)
