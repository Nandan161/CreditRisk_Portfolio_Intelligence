import pandas as pd
import pytest

from src.dashboard_analytics import (
    stage_summary, scenario_summary, grade_analysis, reconcile_totals,
    scenario_sensitivity, filter_portfolio, portfolio_explorer_summary,
)
from src.ifrs9_ecl import load_config, calculate_loan_ecl
from src.basel_irb import calculate_basel_capital


def portfolio():
    loans = pd.DataFrame([
        {"loan_id": i, "origination_pd": 0.01, "pit_pd": 0.01 + i * 0.001,
         "ttc_pd": 0.008 + i * 0.001, "ltv": 60 + i * 5, "ead": 100000 + i * 1000,
         "property_value": 180000, "dpd": i * 20, "remaining_term": 10,
         "eir": 0.04, "region": "South East", "credit_grade": ["A", "B", "C", "D", "E", "F"][i % 6],
         "product_type": "Fixed 5Y", "observed_default": i % 2}
        for i in range(6)
    ])
    return loans


def test_stage_grade_and_basel_reconcile():
    config = load_config()
    loans = portfolio()
    ifrs9 = calculate_loan_ecl(loans, config)
    basel = calculate_basel_capital(loans, config)
    stage = stage_summary(ifrs9)
    grade = grade_analysis(ifrs9, basel, config)
    assert reconcile_totals(ifrs9, basel, grade) == {
        "Stage EAD": True, "Grade EAD": True, "Stage ECL": True,
        "Grade ECL": True, "Basel RWA": True, "Basel capital": True,
    }
    assert stage.iloc[-1]["Accounts"] == 6


def test_scenario_sensitivity_is_normalized_and_deterministic():
    config = load_config()
    loans = portfolio()
    sensitivity = scenario_sensitivity(loans, config, [0.0, 0.25, 1.0])
    assert len(sensitivity) == 3
    assert sensitivity["Weighted ECL"].is_monotonic_increasing


def test_scenario_summary_is_complete():
    config = load_config()
    out = calculate_loan_ecl(portfolio(), config)
    summary = scenario_summary(out)
    assert set(summary["Metric"]) == {"Base", "Upside", "Downside", "Weighted"}


def test_filter_portfolio_and_summary_are_consistent():
    frame = portfolio().assign(
        stage=[1, 1, 2, 2, 3, 3],
        weighted_ecl=[100, 200, 300, 400, 500, 600],
        downturn_lgd_after_floor=[0.1, 0.2, 0.2, 0.3, 0.3, 0.4],
    )
    filtered = filter_portfolio(
        frame,
        credit_grades=["A", "B", "C"],
        stages=[1, 2],
        ltv_bands=["<=60%", "61-80%"],
        pd_range=(0.0, 0.02),
        ead_range=(0.0, 104000),
    )
    summary = portfolio_explorer_summary(filtered)
    assert summary["Accounts"] == len(filtered)
    assert summary["Filtered EAD"] == float(filtered["ead"].sum())
    assert summary["Filtered ECL"] == float(filtered["weighted_ecl"].sum())
