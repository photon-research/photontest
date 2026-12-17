import pandas as pd
import pytest

from photontest.data_sources import binance_funding_rates as funding


@pytest.fixture(autouse=True)
def isolated_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(funding, '_manifest_path', lambda market: tmp_path / 'manifest.json')


@pytest.mark.parametrize('offset', [-10, -40])
def test_funding_events_map_to_closed_shifted_session(tmp_path, monkeypatch, offset):
    boundary = pd.Timestamp('2024-01-02', tz='UTC') + pd.Timedelta(days=1, minutes=offset)
    events = pd.DatetimeIndex([boundary - pd.Timedelta(minutes=1), boundary,
                              boundary + pd.Timedelta(minutes=1)])
    path = tmp_path / 'BTCUSDT.parquet'
    pd.DataFrame({'funding_rate': [.01, .02, .04]}, index=events).to_parquet(path)
    monkeypatch.setattr(funding, '_symbol_path', lambda market, symbol: path)
    result = funding.load_daily_funding_rates(start_date='2024-01-01', end_date='2024-01-04',
        symbols=['BTCUSDT'], bar_offset_minutes=offset)
    assert result.loc[(boundary, 'BTCUSDT'), 'funding_rate'] == pytest.approx(.03)
    assert result.loc[(boundary + pd.Timedelta(days=1), 'BTCUSDT'), 'funding_rate'] == .04


def test_default_funding_mapping_stays_utc_day(tmp_path, monkeypatch):
    path = tmp_path / 'BTCUSDT.parquet'
    pd.DataFrame({'funding_rate': [.01, .02]},
        index=pd.to_datetime(['2024-01-02 00:00', '2024-01-02 23:59'], utc=True)).to_parquet(path)
    monkeypatch.setattr(funding, '_symbol_path', lambda market, symbol: path)
    result = funding.load_daily_funding_rates(start_date='2024-01-02', end_date='2024-01-02', symbols=['BTCUSDT'])
    assert len(result) == 1
    assert result.iloc[0]['funding_rate'] == pytest.approx(.03)
