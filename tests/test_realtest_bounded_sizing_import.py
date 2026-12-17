from pathlib import Path
import pytest
from photontest.rts_import import import_rts


def source(tmp_path,field,other='',settings='AccountSize: 10000'):
 p=tmp_path/'sizing.rts'
 p.write_text(f'Settings:\n    {settings}\nStrategy: Probe\n    Side: Long\n    EntrySetup: C>0\n    {field}\n'+other)
 return p


@pytest.mark.parametrize('field,basis,scale',[
 ('Allocation: 10000','start',1.),
 ('Allocation: (10000)','start',1.),
 ('Allocation: (S.Equity) * (0.5)','own',.5),
 ('Allocation: (S.StartEquity * 0.5)','start',.5),
 ('Allocation: (Combined(S.Equity)) / (2)','combined',.5),
])
def test_bounded_allocation_forms(tmp_path,field,basis,scale):
 cfg,notes=import_rts(source(tmp_path,field))
 assert not [n.message for n in notes if n.level=='error']
 st=cfg['strategies'][0]
 assert st['allocation_basis']==basis
 assert st.get('allocation_scale',1.)==scale


def test_literal_dollars_use_resolved_sleeve_start(tmp_path):
 cfg,notes=import_rts(source(tmp_path,'StartPercent: 25\n    Allocation: 10000',
   'Strategy: Other\n    Side: Long\n    EntrySetup: 0\n    StartPercent: 75\n'))
 assert not [n.message for n in notes if n.level=='error']
 assert cfg['strategies'][0]['allocation_basis']=='start'
 assert cfg['strategies'][0]['allocation_scale']==4.


def test_literal_dollars_use_account_start_without_explicit_sleeves(tmp_path):
 cfg,notes=import_rts(source(tmp_path,'Allocation: 10000',
   'Strategy: Other\n    Side: Long\n    EntrySetup: 0\n'))
 assert not [n.message for n in notes if n.level=='error']
 assert cfg['strategies'][0]['allocation_scale']==1.


@pytest.mark.parametrize('value,expected',[(0,0),(2.5,3),(3.5,4)])
@pytest.mark.parametrize('scope',['Combined','StatsGroup: Risk\n    Using: Probe'])
def test_fractional_group_maxpositions_native_half_up(tmp_path,value,expected,scope):
 cfg,notes=import_rts(source(tmp_path,'Quantity: 10',f'{scope}:\n    MaxPositions: {value}\n' if scope=='Combined' else f'{scope}\n    MaxPositions: {value}\n'))
 assert not [n.message for n in notes if n.level=='error']
 groups=cfg['engine_options']['stats_groups']
 assert next(g['max_positions'] for g in groups.values() if 'max_positions' in g)==expected


@pytest.mark.parametrize('value,expected',[(0,2147483647),(1,1),(2.5,3),(3.5,4)])
def test_native_turn_count_coercion(tmp_path,value,expected):
 cfg,notes=import_rts(source(tmp_path,f'MaxPerTurn: {value}'))
 assert not [n.message for n in notes if n.level=='error']
 assert cfg['strategies'][0]['max_per_turn']==expected
