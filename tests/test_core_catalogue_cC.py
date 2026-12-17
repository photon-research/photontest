"""Compiled-core integration of imported catalogue functions and native trade statistics."""
import functools
import pytest
from photontest.engine.core.corpus import catalogue_case
from photontest.engine.core.harness import run_parity

@pytest.mark.parametrize('family',['subset_a','mode','selector','tracker','cash','capital'])
@pytest.mark.parametrize('seed',range(3))
def test_catalogue_functions_run_in_core_and_match_loop(family,seed):
    report=run_parity(functools.partial(catalogue_case,seed,family),rewind_splits=1 if seed==0 else 0)
    assert report.mismatch is None,report.mismatch

@pytest.mark.parametrize('family',['subset_a','mode','selector','tracker','cash','capital'])
@pytest.mark.parametrize('seed',range(3))
def test_imported_trade_stat_wrapper_matches_core(family,seed):
    from photontest.engine.core.corpus import catalogue_trade_case
    report=run_parity(functools.partial(catalogue_trade_case,seed,family),rewind_splits=1 if seed==0 else 0)
    assert report.mismatch is None,report.mismatch

@pytest.mark.parametrize('family',['subset_a','mode','selector','tracker','cash','capital'])
@pytest.mark.parametrize('seed',range(3))
def test_supplied_group_columns_run_in_core(family,seed):
    from photontest.engine.core.corpus import catalogue_group_case
    report=run_parity(functools.partial(catalogue_group_case,seed,family),rewind_splits=1 if seed==0 else 0)
    assert report.mismatch is None,report.mismatch
