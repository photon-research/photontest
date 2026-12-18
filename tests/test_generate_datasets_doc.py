"""docs/reference/DATASETS.generated.md is generated from FlexData's catalog and checked for staleness."""
from __future__ import annotations

import pytest

from photontest.data_sources import datasets
from tools import generate_datasets_doc as gen


@pytest.mark.bookkeeping  # a derived file or hand list is behind: python tools/refresh_generated.py
def test_committed_datasets_doc_is_current() -> None:
    pytest.importorskip("photondata", reason="the table is generated from the FlexData catalog")
    assert gen.main(["--check"]) == 0


def test_without_flexdata_the_generator_says_so_and_exits_non_zero(monkeypatch, capsys) -> None:
    def missing():
        raise ValueError("StoreValue reads FlexData's dataset catalog, but flexdata is not installed")

    monkeypatch.setattr(datasets, "default_provider", missing)
    with pytest.raises(SystemExit) as stop:
        gen.main(["--check"])
    assert stop.value.code == 2
    assert "flexdata is not installed" in capsys.readouterr().err
