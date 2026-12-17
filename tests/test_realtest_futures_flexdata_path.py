"""FlexData continuous futures requests retain their logical symbol identity."""

import sys
import types

import pandas as pd


def _panel(symbols):
    dates = pd.date_range("2026-01-02 09:30", periods=2, freq="h", tz="America/Chicago")
    index = pd.MultiIndex.from_product([dates, symbols], names=["time", "symbol"])
    values = []
    for date, symbol in index:
        base = 100 if symbol == "ES" else 200
        values.append((base, base + 1, base - 1, base + 0.5, 10, base + 0.25, "contract"))
    frame = pd.DataFrame(
        values,
        index=index,
        columns=["open", "high", "low", "close", "volume", "vwap", "contract"],
    )
    frame.attrs["provider_note"] = "preserve me"
    frame.attrs["source_metadata"] = {symbol: {"point_value": 50} for symbol in symbols}
    return frame


def _install_flexdata(monkeypatch, get):
    capability = types.ModuleType("photontest.data_sources.flexdata_capability")
    capability.require_flexdata_capability = lambda: None
    monkeypatch.setitem(sys.modules, "photontest.data_sources.flexdata_capability", capability)
    monkeypatch.setitem(sys.modules, "photondata", types.SimpleNamespace(get=get))


def test_root_and_continuous_requests_share_fetch_and_keep_both_identities(monkeypatch):
    calls = []

    def get(symbols, **kwargs):
        calls.append((symbols, kwargs))
        return _panel(["ES"])

    _install_flexdata(monkeypatch, get)

    from photontest.data import load_flexdata

    result = load_flexdata(
        ["ES", "es.n.0"], market="futures", timeframe="1h",
        start="2026-01-02", end="2026-01-03", session="full",
        include_contract=True, realtime=False, sync=False,
    )

    assert len(calls) == 1
    assert calls[0][0] == ["ES"]
    assert calls[0][1] == {
        "start": "2026-01-02", "end": "2026-01-03", "timeframe": "1h",
        "market": "futures", "realtime": False, "stack": True,
        "session": "full", "include_contract": True, "sync": False,
    }
    assert set(result.index.get_level_values("symbol")) == {"ES", "ES.N.0"}
    root = result.xs("ES", level="symbol")
    continuous = result.xs("ES.N.0", level="symbol")
    pd.testing.assert_frame_equal(root, continuous)
    assert root.index.tz is not None
    assert result["contract"].tolist() == ["contract"] * 4
    assert result.attrs["provider_note"] == "preserve me"
    assert result.attrs["source_metadata"] == {"ES": {"point_value": 50}}
    assert result.attrs["timeframe"] == "1h"


def test_suffix_only_request_uses_root_and_canonicalizes_case(monkeypatch):
    calls = []

    def get(symbols, **kwargs):
        calls.append(symbols)
        return _panel(["MES"])

    _install_flexdata(monkeypatch, get)

    from photontest.data import load_flexdata

    result = load_flexdata(["mEs.N.0"], market="futures")

    assert calls == [["mEs"]]
    assert set(result.index.get_level_values("symbol")) == {"MES.N.0"}


def test_only_exact_continuous_suffix_is_normalized(monkeypatch):
    calls = []
    requested = ["ES.c.0", "ESH7"]

    def get(symbols, **kwargs):
        calls.append(symbols)
        return _panel(requested)

    _install_flexdata(monkeypatch, get)

    from photontest.data import load_flexdata

    result = load_flexdata(requested, market="futures")

    assert calls == [requested]
    assert set(result.index.get_level_values("symbol")) == set(requested)


def test_continuous_identity_remaps_instrument_metadata_without_changing_provider(monkeypatch):
    supplied=_panel(['ES'])
    supplied.attrs['instrument_metadata_by_symbol']={'ES': {'point_value':50,'price_currency':'USD'}}
    _install_flexdata(monkeypatch,lambda symbols,**kwargs: supplied)
    from photontest.data import load_flexdata
    result=load_flexdata(['ES.n.0'],market='futures',sync=False)
    assert result.attrs['instrument_metadata_by_symbol']=={'ES.N.0': {'point_value':50,'price_currency':'USD'}}
    assert supplied.attrs['instrument_metadata_by_symbol']=={'ES': {'point_value':50,'price_currency':'USD'}}
