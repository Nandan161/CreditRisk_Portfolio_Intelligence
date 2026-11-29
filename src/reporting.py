"""Reporting metadata and export helpers for CreditRisk Portfolio Intelligence."""
from __future__ import annotations

import io
from typing import Iterable

import pandas as pd
from openpyxl import Workbook


METHODOLOGY_NOTE = (
    "Educational synthetic project. IFRS 9 ECL and Basel outputs are illustrative; "
    "this is not an approved regulatory model or production banking system."
)


def add_report_metadata(frame: pd.DataFrame, reporting_date: str) -> pd.DataFrame:
    """Copy a report frame and add the reporting date and methodology disclaimer."""
    out = frame.copy()
    out.insert(0, "Reporting Date", reporting_date)
    out["Methodology Note"] = METHODOLOGY_NOTE
    return out


def build_excel_workbook(
    sheets: Iterable[tuple[str, pd.DataFrame]], reporting_date: str
) -> bytes:
    """Build an XLSX workbook with each analysis on a separate sheet."""
    workbook = Workbook()
    workbook.remove(workbook.active)

    method = workbook.create_sheet("Methodology")
    method.append(["CreditRisk Portfolio Intelligence reporting metadata"])
    method.append(["Reporting date", reporting_date])
    method.append(["Methodology note", METHODOLOGY_NOTE])

    for name, frame in sheets:
        sheet = workbook.create_sheet(name[:31])
        sheet.append(["Reporting date", reporting_date])
        sheet.append(["Methodology note", METHODOLOGY_NOTE])
        sheet.append([])
        sheet.append(list(frame.columns))
        for row in frame.itertuples(index=False, name=None):
            sheet.append(list(row))

    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()
