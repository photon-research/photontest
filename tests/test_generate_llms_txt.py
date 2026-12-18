"""llms.txt / llms-full.txt are generated from the DSL reference and checked for staleness."""
from __future__ import annotations

import shutil

import pytest

from tools import generate_llms_txt as gen


@pytest.mark.bookkeeping  # a derived file or hand list is behind: python tools/refresh_generated.py
def test_committed_llms_files_are_current() -> None:
    assert gen.main(["--check"]) == 0


def test_full_guide_rebases_inline_links_without_changing_examples() -> None:
    source = gen.ROOT / gen.REFERENCE
    contents = """[Limit](../LIMITATIONS.md#timer) [Local
section](#setup)
![Diagram](<../samples/example plot.png>) [Example folder](../../examples/rts/)
[Outside](https://example.com/) `[Inline example](file.md)`

````md
[Code example](file.md)
```
[Still code](file.md)
````
"""

    assert gen._rebase_links(source, contents) == """[Limit](docs/LIMITATIONS.md#timer) [Local
section](docs/reference/DSL_REFERENCE.md#setup)
![Diagram](<docs/samples/example plot.png>) [Example folder](examples/rts/)
[Outside](https://example.com/) `[Inline example](file.md)`

````md
[Code example](file.md)
```
[Still code](file.md)
````
"""


def test_check_passes_after_generation_and_fails_after_a_reference_edit(tmp_path, monkeypatch) -> None:
    for doc in [gen.REFERENCE, *gen.AGENT_DOCS]:
        (tmp_path / doc).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(gen.ROOT / doc, tmp_path / doc)
    shutil.copytree(gen.ROOT / gen.DSL_DOCS, tmp_path / gen.DSL_DOCS, dirs_exist_ok=True)
    monkeypatch.setattr(gen, "ROOT", tmp_path)
    monkeypatch.setattr(gen, "INDEX_PATH", tmp_path / "llms.txt")
    monkeypatch.setattr(gen, "FULL_PATH", tmp_path / "llms-full.txt")

    with pytest.raises(SystemExit, match="stale"):
        gen.main(["--check"])  # nothing generated yet
    assert gen.main([]) == 0
    assert gen.main(["--check"]) == 0

    index = (tmp_path / "llms.txt").read_text(encoding="utf-8")
    assert "(docs/reference/DSL_REFERENCE.md#strategy-fields)" in index
    assert "- run_rts_script" in index
    assert "<!-- source: docs/reference/dsl/" in (tmp_path / "llms-full.txt").read_text(encoding="utf-8")

    reference = tmp_path / gen.REFERENCE
    reference.write_text(reference.read_text(encoding="utf-8") + "\n## New section\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="stale"):
        gen.main(["--check"])
