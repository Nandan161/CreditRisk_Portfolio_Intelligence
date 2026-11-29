"""Streamlit dashboard for the synthetic educational portfolio project."""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_generator import generate_mortgages, generate_drifted_snapshot
from src.ifrs9_ecl import load_config, calculate_loan_ecl, portfolio_summary
from src.basel_irb import calculate_basel_capital
from src.monitoring_drift import calculate_monitoring, roc_auc_gini, brier_score, grade_calibration, build_html_report

ROOT = Path(__file__).resolve().parent


@st.cache_data
def baseline_data(seed: int, n: int) -> pd.DataFrame:
    return generate_mortgages(n, seed)


@st.cache_data
def drifted_data(seed: int, n: int) -> pd.DataFrame:
    base = generate_mortgages(n, seed)
    return generate_drifted_snapshot(base, seed + 1)


st.set_page_config(page_title="IFRS 9 & Basel Educational Engine", layout="wide")
st.title("IFRS 9 / Basel Educational Portfolio Engine")
st.caption("100% synthetic data. Illustrative assumptions. Not regulatory-compliant, audit-approved or official Basel calculation.")

config = load_config(ROOT / "config.yaml")
baseline = baseline_data(config["seed"], config["n_loans"])
drifted = drifted_data(config["seed"], config["n_loans"])

with st.sidebar:
    st.header("Scenario weights")
    base_w = st.slider("Base", 0.0, 1.0, float(config["scenarios"]["weights"]["Base"]), 0.05)
    upside_w = st.slider("Upside", 0.0, 1.0, float(config["scenarios"]["weights"]["Upside"]), 0.05)
    remaining = 1.0 - base_w - upside_w
    downside_w = st.slider("Downside", 0.0, 1.0, float(config["scenarios"]["weights"]["Downside"]), 0.05)
    st.caption("Downside weight is user-controlled; weights must sum to one.")
    unemployment = st.slider("Downside unemployment delta (pp)", -2.0, 6.0, float(config["scenarios"]["Downside"]["unemployment_delta_pp"]), 0.25)
    hpi = st.slider("Downside HPI delta (%)", -20.0, 10.0, float(config["scenarios"]["Downside"]["hpi_delta_pct"]), 1.0)

    if abs(base_w + upside_w + downside_w - 1.0) > 1e-9:
        st.error("Scenario weights must sum to exactly one")
        st.stop()

    if unemployment != 0 or hpi != 0:
        pass

scenario_config = copy.deepcopy(config)
scenario_config["scenarios"]["weights"] = {"Base": base_w, "Upside": upside_w, "Downside": downside_w}
scenario_config["scenarios"]["Downside"]["unemployment_delta_pp"] = unemployment
scenario_config["scenarios"]["Downside"]["hpi_delta_pct"] = hpi

ifrs9 = calculate_loan_ecl(baseline, scenario_config)
basel = calculate_basel_capital(baseline, config)

st.subheader("Accounting ECL vs regulatory capital")
st.caption("ECL and Basel outcomes are separate concepts; use GBP as currency, formula outputs are not official capital estimates.")

tab1, tab2, tab3 = st.tabs(["IFRS 9 staging", "Grade ECL vs Basel", "Monitoring"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Weighted ECL (GBP)", f"{ifrs9['weighted_ecl'].sum():,.0f}")
    c2.metric("ECL / EAD", f"{ifrs9['weighted_ecl'].sum() / ifrs9['ead'].sum():.2%}")
    c3.metric("Total EAD (GBP)", f"{ifrs9['ead'].sum():,.0f}")
    stage = ifrs9.groupby("stage").agg(loan_count=("loan_id", "count"), weighted_ecl=("weighted_ecl", "sum"), ead=("ead", "sum"))
    stage["ecl_ead"] = stage["weighted_ecl"] / stage["ead"]
    st.dataframe(stage.reset_index(), use_container_width=True)
    st.caption("Stage 3 uses LGD × EAD discounted one period as an explicitly simplified defaulted-asset proxy, not the full IFRS 9 cash-shortfall method.")

with tab2:
    merged = ifrs9.groupby("credit_grade", observed=True).agg(ifrs9_ecl=("weighted_ecl", "sum"), ead=("ead", "sum"))
    basel_grade = basel.groupby("credit_grade", observed=True).agg(expected_loss=("expected_loss", "sum"), capital=("capital_requirement", "sum"), rwa=("rwa", "sum"))
    grade = merged.join(basel_grade).reset_index()
    st.dataframe(grade, use_container_width=True)
    st.bar_chart(grade.set_index("credit_grade")[["ifrs9_ecl", "expected_loss", "capital", "rwa"]])
    st.caption("All amounts in GBP. Expected loss = PD × LGD × EAD; capital is K × EAD; RWA = K × 12.5 × EAD.")

with tab3:
    monitoring = calculate_monitoring(baseline, drifted, ["ltv", "ead", "pit_pd"], config)
    auc, gini = roc_auc_gini(drifted["observed_default"].to_numpy(), drifted["pit_pd"].to_numpy())
    brier = brier_score(drifted["observed_default"].to_numpy(), drifted["pit_pd"].to_numpy())
    calibration = grade_calibration(drifted)
    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC", f"{auc:.4f}")
    m2.metric("Gini", f"{gini:.4f}")
    m3.metric("Brier score", f"{brier:.4f}")
    st.dataframe(monitoring, use_container_width=True)
    st.dataframe(calibration, use_container_width=True)
    report = build_html_report(monitoring, calibration, auc, gini, brier)
    st.download_button("Download self-contained HTML report", report, file_name="monitoring_report.html", mime="text/html")
