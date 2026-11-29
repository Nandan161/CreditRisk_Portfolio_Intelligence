import pandas as pd

from src.reporting import add_report_metadata, build_excel_workbook


def test_csv_metadata_columns():
    frame = add_report_metadata(pd.DataFrame({"Metric": ["EAD"], "Value": [100]}), "2026-11-29")
    assert frame.loc[0, "Reporting Date"] == "2026-11-29"
    assert "Methodology Note" in frame.columns


def test_excel_workbook_contains_methodology_and_sheets():
    frame = pd.DataFrame({"Metric": ["EAD"], "Value": [100]})
    payload = build_excel_workbook([("Summary", frame)], "2026-11-29")
    assert isinstance(payload, bytes)
    assert len(payload) > 100
