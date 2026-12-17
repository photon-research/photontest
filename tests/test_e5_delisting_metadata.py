"""Authored delisting facts reach the existing instrument metadata seam."""
from pathlib import Path

import pytest

from photontest.rts_import import import_rts


def _source(tmp_path: Path, *, sym_info=None, value_file=None):
    (tmp_path / "prices.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume\n"
        "2024-01-02,AAA,10,11,9,10,100\n"
        "2024-01-03,AAA,10,11,9,10,100\n"
    )
    source = tmp_path / "case.rts"
    source.write_text(
        "Import:\n    DataSource: CSV\n"
        "    CSVFields: Date,Symbol,Open,High,Low,Close,Volume\n"
        "    CSVFile: prices.csv\n"
        + (f"    SymInfoFile: {sym_info}\n" if sym_info else "")
        + "\nSettings:\n    StartDate: 2024-01-02\n    EndDate: 2024-01-03\n"
        + (f"\nData:\n    DataValueFile: {value_file}\n    Tick: #DataValueFile #DVFFill\n" if value_file else "")
        + "\nStrategy: S\n    EntrySetup: C > 0\n    ExitRule: 0\n"
    )
    return source


@pytest.mark.parametrize("value", ["20240103", "2024-01-03"])
def test_syminfo_delist_date_reaches_metadata_without_inventing_economics(tmp_path, value):
    info = tmp_path / "info.csv"
    info.write_text(f"Symbol,DelistDate\nAAA,{value}\n")
    cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv"))
    assert not [note for note in notes if note.level == "error"]
    assert cfg["engine_options"]["instrument_metadata_by_symbol"] == {
        "AAA": {"delist_date": "2024-01-03", "delisting_source": str(info.resolve())}
    }


@pytest.mark.parametrize("point_value", ["1", "1.0"])
def test_bound_syminfo_retains_authored_currency_and_point_value(tmp_path, point_value):
    info = tmp_path / "info.csv"
    info.write_text(f"Symbol,Currency,PointValue,DelistDate\nAAA,USD,{point_value},2024-01-03\n")
    authored = r"H:\research\info.csv"
    cfg, notes = import_rts(_source(tmp_path, sym_info=authored), file_bindings={authored: info})
    assert not [note for note in notes if note.level == "error"]
    assert cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"] == {
        "delist_date": "2024-01-03", "delisting_source": str(info.resolve()),
        "price_currency": "USD", "point_value": 1.0,
    }


@pytest.mark.parametrize("column", ["DelistDate", "delist_date"])
def test_explicit_exchange_value_file_delisting_reaches_metadata(tmp_path, column):
    specs = tmp_path / "specs.csv"
    specs.write_text(f"Date,Symbol,Tick,{column}\n2024-01-02,AAA,0.01,20240103\n")
    cfg, notes = import_rts(_source(tmp_path, value_file="specs.csv"))
    assert not [note for note in notes if note.level == "error"]
    assert cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]["delist_date"] == "2024-01-03"
    assert cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]["delisting_source"] == str(specs.resolve())


def test_bound_exchange_file_without_delisting_keeps_evidence_unknown(tmp_path):
    specs = tmp_path / "specs.csv"
    specs.write_text("Date,Symbol,Tick\n2024-01-02,AAA,0.01\n")
    authored = r"H:\research\exchange_specs.csv"
    cfg, notes = import_rts(_source(tmp_path, value_file=authored), file_bindings={authored: specs})
    assert not [note for note in notes if note.level == "error"]
    assert not cfg["engine_options"].get("instrument_metadata_by_symbol")


def test_conflicting_explicit_sources_do_not_silently_overwrite_date(tmp_path):
    (tmp_path / "info.csv").write_text("Symbol,DelistDate\nAAA,20240103\n")
    (tmp_path / "specs.csv").write_text("Date,Symbol,Tick,delist_date\n2024-01-02,AAA,0.01,20240102\n")
    _cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv", value_file="specs.csv"))
    assert any(note.level == "error" and "Conflicting delisting evidence" in note.message for note in notes)


@pytest.mark.parametrize("value", ["", "0", "0.0", "null", "9999-12-31"])
def test_unknown_syminfo_delist_dates_do_not_confirm_endings(tmp_path, value):
    (tmp_path / "info.csv").write_text(f"Symbol,DelistDate\nAAA,{value}\n")
    cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv"))
    assert not [note for note in notes if note.level == "error"]
    assert not cfg["engine_options"].get("instrument_metadata_by_symbol")


@pytest.mark.parametrize("header,row", [
    ("Symbol,DelistDate", "AAA,invalid"),
    ("Symbol,DelistDate", ",20240103"),
    ("DelistDate", "20240103"),
])
def test_unusable_delisting_evidence_is_an_explicit_import_error(tmp_path, header, row):
    (tmp_path / "info.csv").write_text(f"{header}\n{row}\n")
    _cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv"))
    assert any(note.level == "error" for note in notes)


def test_repeated_syminfo_dates_follow_native_last_nonblank_precedence(tmp_path):
    (tmp_path / "info.csv").write_text("Symbol,DelistDate\nAAA,20240103\nAAA,20240102\nAAA,\n")
    cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv"))
    assert not [note for note in notes if note.level == "error"]
    assert cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]["delist_date"] == "2024-01-02"


@pytest.mark.parametrize("column,value", [("Type", "Futures"), ("TickSize", "0.01")])
def test_delisting_evidence_retained_with_settled_syminfo_fields(tmp_path, column, value):
    (tmp_path / "info.csv").write_text(f"Symbol,DelistDate,{column}\nAAA,20240103,{value}\n")
    _cfg, notes = import_rts(_source(tmp_path, sym_info="info.csv"))
    assert not [note for note in notes if note.level == "error"]
    assert _cfg["engine_options"]["instrument_metadata_by_symbol"]["AAA"]["delist_date"] == "2024-01-03"
    assert _cfg["engine_options"]["realtest_data_bindings"]["economics"] is True


def test_direct_import_execution_accepts_date_only_metadata(tmp_path):
    from photontest import realtest_execution as rx

    (tmp_path / "info.csv").write_text("Symbol,DelistDate\nAAA,20240103\n")
    source = _source(tmp_path, sym_info="info.csv")
    cfg, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    data = rx.load_ohlcv_csv(tmp_path / "prices.csv")
    results = rx._run_photon(cfg, {}, data, engine_option_overrides={"bar_core": "off"})
    assert results
