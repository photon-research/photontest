import numpy as np
import pytest
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.types import RT_BOUNDED_GROUP_CAP_FIELDS,RT_BOUNDED_GROUP_CAP_INDEX


def compile_cap(field,value,*,strategy=None,extra=None,realtest=True):
 mats={k:np.full((3,2),100.) for k in ['O','H','L','C']}
 mats['is_in_universe']=np.ones((3,2),bool)
 st=strategy or AdvancedStrategy('Probe','long','C>0','0',quantity=10,qty_type='shares')
 options={'stats_groups':{'Risk':{'strategies':['Probe'],field:value}},**(extra or {})}
 if realtest: options.update(allocator_mode='realtest',selector_mode='realtest')
 return compile_portfolio([st],mats,options,10000.)


@pytest.mark.parametrize('field',RT_BOUNDED_GROUP_CAP_FIELDS)
def test_new_caps_keep_ten_column_contract_and_authored_zero(field):
 p=compile_cap(field,0.)
 assert p.stats_group_cap_values.shape==(1,10)
 assert p.stats_group_bounded_cap_values.shape==(1,8)
 assert p.stats_group_bounded_cap_values[0,RT_BOUNDED_GROUP_CAP_INDEX[field]]==0.


@pytest.mark.parametrize('value',['C*10',np.nan,np.inf,-np.inf])
def test_bad_authored_cap_is_error_instead_of_disabled_group(value):
 with pytest.raises(ValueError,match='max_new_invested.*finite'):
  compile_cap('max_new_invested',value)


def test_python_selector_cannot_silently_ignore_new_cap():
 with pytest.raises(ValueError,match='max_new_invested.*RealTest'):
  compile_cap('max_new_invested',1500.,realtest=False)


def test_aggregate_pyramiding_cannot_bypass_new_cap():
 st=AdvancedStrategy('Probe','long','C>0','0',quantity=10,qty_type='shares',allow_pyramid=True,max_pyramid=3)
 with pytest.raises(ValueError,match='max_new_invested.*pyramid'):
  compile_cap('max_new_invested',1500.,strategy=st)


@pytest.mark.parametrize('extra',[{'asset_class':'futures'},{'futures_margin':1000.}])
def test_minfreecash_names_unsupported_futures_margin(extra):
 with pytest.raises(ValueError,match='min_free_cash.*futures'):
  compile_cap('min_free_cash',0.,extra=extra)


def test_benchmark_owner_fees_are_not_injected_into_account():
 st=AdvancedStrategy('Probe','long','0','0',is_tracker=True,owner_fees_in_out=[])
 with pytest.raises(ValueError,match='FeesList.*Benchmark|FeesList.*tracker'):
  compile_cap('max_new_invested',1500.,strategy=st)
