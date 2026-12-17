"""Parameters by name and Strategy subsets from Python (variant_source / run_script)."""
import json

import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_variants import run_script, variant_source

BARS = """Date,Symbol,Open,High,Low,Close,Volume
2025-01-06,AAA,100,102,99,101,10000
2025-01-07,AAA,102,104,101,103,10000
2025-01-08,AAA,104,106,103,105,10000
2025-01-09,AAA,106,108,105,107,10000
2025-01-10,AAA,108,110,107,109,10000
2025-01-06,BBB,50,51,49,50,10000
2025-01-07,BBB,51,52,50,51,10000
2025-01-08,BBB,52,53,51,52,10000
2025-01-09,BBB,53,54,52,53,10000
2025-01-10,BBB,54,55,53,54,10000
"""
BOOK = """Settings:
    StartDate: 2025-01-06
    EndDate: Latest
    AccountSize: 100000
Parameters:
    SizeHedge: 20
    Len: from 5 to 10 step 1
Template: Base
    Side: Long
    QtyType: Shares
    Quantity: SizeHedge
    ExitRule: BarsHeld >= 2
Strategy: a
    Using: Base
    EntrySetup: BarNum = 1 and C > SizeHedge
Strategy: b
    Using: Base
    Quantity: 7
    EntrySetup: BarNum = 2
Strategy: c
    Using: Base
    Quantity: 3
    EntrySetup: BarNum = 3
StatsGroup: AB
    Using: a, b
StatsGroup: OnlyC
    Using: c
"""


@pytest.fixture
def book(tmp_path):
    (tmp_path / 'bars.csv').write_text(BARS)
    path = tmp_path / 'book.rts'
    path.write_text(BOOK)
    return path, str(tmp_path / 'bars.csv')


def _same(left, right):
    dump = lambda r: json.dumps(r.results, default=str, sort_keys=True)
    assert dump(left) == dump(right)


def _strategy_trades(result, name):
    row = next(r for r in result.results if r.get('strategy_name') == name)
    return row['trades']


def test_no_arguments_returns_effective_source(book):
    from photontest.rts_import import parse_rts_text
    path, _ = book
    assert variant_source(path) == parse_rts_text(BOOK, source_path=path).effective_source


def test_params_by_name(book):
    path, _ = book
    before = variant_source(path).splitlines()
    after = variant_source(path, params={'SizeHedge': 30}).splitlines()
    assert len(before) == len(after)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert changed == [('    SizeHedge: 20', '    SizeHedge: 30')]
    # Names are case-insensitive like RTS; a range is replaced by the scalar; floats keep their value.
    text = variant_source(path, params={'sizehedge': 2.5, 'Len': 7})
    assert '    SizeHedge: 2.5' in text and '    Len: 7\n' in text and 'step' not in text


def test_param_unknown_name(book):
    path, _ = book
    with pytest.raises(KeyError) as info:
        variant_source(path, params={'Nope': 1})
    assert 'Nope' in str(info.value) and 'SizeHedge' in str(info.value) and 'Len' in str(info.value)
    with pytest.raises(ValueError):
        variant_source(path, params={'SizeHedge': float('nan')})
    with pytest.raises(ValueError):
        variant_source(path, params={'SizeHedge': True})


def test_keep_strategies(book):
    path, _ = book
    text = variant_source(path, keep=['a', 'B'])
    assert 'Strategy: a' in text and 'Strategy: b' in text and 'Strategy: c' not in text
    assert 'StatsGroup: AB' in text and 'Using: a, b' in text
    assert 'StatsGroup: OnlyC' not in text  # left empty, so removed
    assert 'Template: Base' in text and 'Parameters:' in text


def test_drop_strategies(book):
    path, data = book
    text = variant_source(path, drop=['b'])
    assert 'Strategy: a' in text and 'Strategy: c' in text and 'Strategy: b' not in text
    assert 'StatsGroup: AB\n    Using: a\n' in text and 'StatsGroup: OnlyC\n    Using: c\n' in text
    result = run_script(path, drop=['b'], data=data)
    hand = BOOK.replace('Strategy: b\n    Using: Base\n    Quantity: 7\n    EntrySetup: BarNum = 2\n', '')
    hand = hand.replace('Using: a, b', 'Using: a')
    manual = run_rts(path, source_text=hand, data=data)
    names = {r.get('strategy_name') for r in result.results}
    assert 'b' not in names and {'a', 'c'} <= names
    for name in ('a', 'c'):
        assert _strategy_trades(result, name) == _strategy_trades(manual, name)
        assert _strategy_trades(result, name)
    _same(result, manual)


def test_keep_drop_errors(book):
    path, _ = book
    with pytest.raises(ValueError):
        variant_source(path, keep=['a'], drop=['b'])
    with pytest.raises(KeyError) as info:
        variant_source(path, keep=['zz'])
    assert 'zz' in str(info.value) and "'a'" in str(info.value)
    with pytest.raises(KeyError):
        variant_source(path, drop=['zz'])
    with pytest.raises(ValueError):
        variant_source(path, keep=[])


def test_param_used_in_template_and_strategy(book):
    path, data = book
    result = run_script(path, params={'SizeHedge': 100}, data=data)
    manual = run_rts(path, source_text=BOOK.replace('SizeHedge: 20', 'SizeHedge: 100'), data=data)
    _same(result, manual)
    # The template quantity changed (a trades 100 shares) and the strategy rule changed (BBB never passes C > 100).
    trades = _strategy_trades(result, 'a')
    assert trades and {t['symbol'] for t in trades} == {'AAA'}
    assert {abs(t['shares']) for t in trades} == {100}
    base = _strategy_trades(run_script(path, data=data), 'a')
    assert {t['symbol'] for t in base} == {'AAA', 'BBB'}


def test_include_files(book, tmp_path):
    path, data = book
    (tmp_path / 'params.rts').write_text('Parameters:\n    SizeHedge: 20\n')
    root = BOOK.replace('Parameters:\n    SizeHedge: 20\n', 'Include: params.rts\nParameters:\n')
    path.write_text(root)
    text = variant_source(path, params={'SizeHedge': 30}, keep=['a'])
    assert '    SizeHedge: 30' in text and 'SizeHedge: 20' not in text
    assert (tmp_path / 'params.rts').read_text() == 'Parameters:\n    SizeHedge: 20\n'
    result = run_script(path, params={'SizeHedge': 30}, data=data)
    manual = run_rts(path, source_text=BOOK.replace('SizeHedge: 20', 'SizeHedge: 30'), data=data)
    _same(result, manual)


def test_source_text_and_multiline_value(book):
    path, data = book
    source = BOOK.replace('    SizeHedge: 20\n', '    SizeHedge: 10 +\n       10\n')
    text = variant_source(path, source_text=source, params={'SizeHedge': 30})
    assert '    SizeHedge: 30' in text and '10 +' not in text
    _same(run_script(path, source_text=source, params={'SizeHedge': 30}, data=data),
          run_rts(path, source_text=BOOK.replace('SizeHedge: 20', 'SizeHedge: 30'), data=data))
    assert path.read_text() == BOOK
