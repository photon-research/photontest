"""The resolved portfolio remains authoritative for managed data loading."""
import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.loader import load


def test_file_backed_snapshot_retains_recipe_and_data_bindings(tmp_path, monkeypatch):
    source = tmp_path / 'case.rts'
    bars = tmp_path / 'bars.csv'
    bars.write_text('Date,Symbol,Open,High,Low,Close,Volume\n' + ''.join(
        f'2025-01-{day:02d},{symbol},100,100,100,100,1000\n'
        for day in range(6, 11) for symbol in ['AAA', 'BBB', 'CCC']))
    (tmp_path / 'info.csv').write_text('Symbol,Type,PointValue,Currency,Sector\nBBB,Futures,50,USD,Tech\nCCC,Futures,5,USD,Finance\n')
    source.write_text('Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n'
        '    BarSize: Daily\n    ExcludeList: AAA\n    RemoveLatest: True\n'
        '    StartDate: 2025-01-07\n    EndDate: 2025-01-09\n    SymInfoFile: info.csv\n'
        'Settings:\n    AccountSize: 10000\n'
        'Strategy: S\n    EntrySetup: ?Sector = "Tech"\n    ExitRule: BarsHeld >= 1\n'
        '    Quantity: 1\n    QtyType: Shares\n')
    config = load(source)
    inline_spec, _, errors = build_run_spec_from_portfolio(config)
    assert not errors, errors
    expected = adapter.load_data(inline_spec)
    assert set(expected.index.get_level_values('symbol')) == {'BBB', 'CCC'}
    assert set(expected.index.get_level_values('date')) == set(pd.to_datetime(['2025-01-07', '2025-01-08']))
    assert expected.loc[(pd.Timestamp('2025-01-07'), 'BBB'), '_rt_meta_0'] == 1

    config.description = 'large snapshot' * 20000
    spec, _, errors = build_run_spec_from_portfolio(config)
    assert not errors, errors
    assert 'portfolio_config_json' not in spec.engine_options
    snapshot = spec.engine_options.pop('_portfolio_config_deferred')
    (tmp_path / spec.engine_options['portfolio_config_path']).write_text(snapshot)

    class Loaded(Exception):
        pass
    original = adapter.load_data
    def inspect(_spec, *args, **kwargs):
        frame = original(_spec, *args, **kwargs)
        pd.testing.assert_frame_equal(frame, expected)
        assert kwargs['portfolio_config'].realtest_source['import_sources'] == config.realtest_source['import_sources']
        raise Loaded
    monkeypatch.setattr(adapter, 'load_data', inspect)
    with pytest.raises(Loaded):
        adapter.run_full_backtest('large', spec, artifact_path=str(tmp_path))
