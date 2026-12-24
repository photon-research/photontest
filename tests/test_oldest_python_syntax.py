"""PhotonTest installs on Python 3.10 and 3.11, but the lanes run on 3.12, whose f-strings allow more."""
import io
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _only_python_312(source: str) -> list[int]:
    """Lines where an f-string holds, inside its braces, a backslash, a comment or its own quote."""
    if sys.version_info < (3, 12):
        try:
            compile(source, "module", "exec")
        except SyntaxError as error:
            return [error.lineno]
        return []
    found, quotes, depth = [], [], []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[token.type]
        if kind == "FSTRING_START":
            quote = token.string.lstrip("rRfFbB")
            if quote in quotes or (quotes and len(quotes[-1]) == 1 and quote[0] == quotes[-1]):
                found.append(token.start[0])
            quotes.append(quote)
            depth.append(0)
        elif kind == "FSTRING_END":
            quotes.pop()
            depth.pop()
        elif quotes:
            if kind == "OP" and token.string in "{}":
                depth[-1] += 1 if token.string == "{" else -1
            inside = any(depth[:-1]) if kind == "FSTRING_MIDDLE" else any(depth)
            if inside and ("\\" in token.string or kind == "COMMENT" or (kind == "STRING" and quotes[-1] in token.string)):
                found.append(token.start[0])
    return found


@pytest.mark.parametrize("line, allowed", [
    ("""f"{a}\\n{b!r:>10}" """, True), ("""f"{d['k']}" """, True), ("""f"{f'{a}'}" """, True),
    ("""f"{g(f'{a}\\0')}" """, False), ("""f"{'\\n'.join(a)}" """, False), ("""f"{d["k"]}" """, False),
])
def test_the_check_knows_what_python_310_refuses(line, allowed):
    assert (_only_python_312(line + "\n") == []) is allowed


def test_every_module_parses_on_the_oldest_python():
    bad = [f"{path.relative_to(ROOT)}:{line}" for package in ("photontest", "photondesk", "photontest_agent", "photontest_mcp", "photontest_bootstrap")
           for path in sorted((ROOT / package).rglob("*.py")) if "node_modules" not in path.parts
           for line in _only_python_312(path.read_text(encoding="utf-8"))]
    assert not bad, f"Python 3.10 and 3.11 cannot read: {bad}"
