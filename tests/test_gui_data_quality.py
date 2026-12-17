import pandas as pd
from photontest.app_services.services.data_quality import analyze_data_quality


def test_analyze_data_quality_respects_nonstandard_date_col_for_anomalies():
    df = pd.DataFrame({
        "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "symbol": ["AAA", "AAA", "AAA"],
        "O": [1.0, 1.0, 1.0],
        "H": [1.0, 1.0, 1.0],
        "L": [1.0, 1.0, 1.0],
        "C": [1.0, 1.0, 1.0],
        "V": [10.0, -5.0, 10.0],
    })
    report = analyze_data_quality(df, file_path="x", date_col="timestamp", symbol_col="symbol")
    neg_vol = [a for a in report.anomalies if a.issue == "negative" and a.field == "V"]
    assert len(neg_vol) == 1
    assert neg_vol[0].date == "2024-01-02"









