"""Reusable aggregation and reconciliation helpers for CreditRisk Portfolio Intelligence."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from copy import deepcopy


GRADES = ["A", "B", "C", "D", "E", "F"]


def safe_ratio(numerator: float, denominator: float) -> float:
    """Return a finite ratio, using zero when the denominator is zero."""
    return float(numerator / denominator) if denominator else 0.0


def stage_summary(ifrs9: pd.DataFrame) -> pd.DataFrame:
    """Create a stage-by-stage and total reconciliation table."""
    rows: list[dict[str, object]] = []
    for stage in [1, 2, 3]:
        subset = ifrs9.loc[ifrs9["stage"] == stage]
        ead = float(subset["ead"].sum())
        ecl = float(subset["weighted_ecl"].sum())
        rows.append({
            "Metric": f"Stage {stage}", "Accounts": len(subset), "EAD": ead,
            "ECL": ecl, "ECL / EAD": safe_ratio(ecl, ead),
        })
    total = pd.DataFrame(rows)
    rows.append({
        "Metric": "Total", "Accounts": int(ifrs9["loan_id"].nunique()),
        "EAD": float(ifrs9["ead"].sum()), "ECL": float(ifrs9["weighted_ecl"].sum()),
        "ECL / EAD": safe_ratio(float(ifrs9["weighted_ecl"].sum()), float(ifrs9["ead"].sum())),
    })
    return pd.DataFrame(rows)


def scenario_summary(ifrs9: pd.DataFrame) -> pd.DataFrame:
    """Summarize Base, Upside, Downside and weighted scenario ECL."""
    scenarios = ["base", "upside", "downside"]
    rows: list[dict[str, object]] = []
    for name in scenarios:
        column = f"ecl_{name}"
        ecl = float(ifrs9[column].sum())
        stage = ifrs9.groupby("stage")[column].sum().to_dict()
        rows.append({
            "Metric": name.title(), "ECL": ecl,
            "ECL / EAD": safe_ratio(ecl, float(ifrs9["ead"].sum())),
            "Stage 1 ECL": float(stage.get(1, 0.0)),
            "Stage 2 ECL": float(stage.get(2, 0.0)),
            "Stage 3 ECL": float(stage.get(3, 0.0)),
        })
    weighted = float(ifrs9["weighted_ecl"].sum())
    stage_weighted = ifrs9.groupby("stage")["weighted_ecl"].sum().to_dict()
    rows.append({
        "Metric": "Weighted", "ECL": weighted,
        "ECL / EAD": safe_ratio(weighted, float(ifrs9["ead"].sum())),
        "Stage 1 ECL": float(stage_weighted.get(1, 0.0)),
        "Stage 2 ECL": float(stage_weighted.get(2, 0.0)),
        "Stage 3 ECL": float(stage_weighted.get(3, 0.0)),
    })
    return pd.DataFrame(rows)


def grade_analysis(ifrs9: pd.DataFrame, basel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build grade-level IFRS 9 and Basel metrics without changing formulas."""
    e = ifrs9.groupby("credit_grade", observed=True).agg(
        Accounts=("loan_id", "nunique"), EAD=("ead", "sum"),
        Average_PIT_PD=("pit_pd", "mean"), IFRS9_ECL=("weighted_ecl", "sum"),
    ).reset_index().rename(columns={"credit_grade": "Credit Grade"})
    b = basel.groupby("credit_grade", observed=True).agg(
        Expected_Loss=("expected_loss", "sum"), Basel_Capital=("capital_requirement", "sum"),
        RWA=("rwa", "sum"), Average_TTC_PD=("ttc_pd_after_floor", "mean"),
        Average_LGD=("downturn_lgd_after_floor", "mean"),
    ).reset_index().rename(columns={"credit_grade": "Credit Grade"})
    out = pd.merge(e, b, on="Credit Grade", how="outer").fillna(0)
    out["Risk Weight"] = np.divide(
        out["RWA"].to_numpy(dtype=float), out["EAD"].to_numpy(dtype=float),
        out=np.zeros(len(out), dtype=float), where=out["EAD"].to_numpy(dtype=float) != 0,
    )
    out["Correlation"] = float(config["basel"]["r"])
    return out.set_index("Credit Grade").reindex(GRADES).dropna(how="all").reset_index()


def build_portfolio_view(ifrs9: pd.DataFrame, basel: pd.DataFrame) -> pd.DataFrame:
    """Join the required loan-level accounting and Basel fields."""
    cols = ["loan_id", "ttc_pd_after_floor", "downturn_lgd_after_floor", "expected_loss",
            "capital_requirement", "k", "rwa"]
    return ifrs9.merge(basel[cols], on="loan_id", how="left", validate="one_to_one")


def calibration_bins(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Bin predicted PIT PD and compare to observed default rate."""
    work = df[["pit_pd", "observed_default"]].copy()
    work["pit_pd"] = work["pit_pd"].clip(0.0, 1.0)
    work["Bin"] = pd.qcut(work["pit_pd"].rank(method="first"), q=n_bins, labels=False)
    out = work.groupby("Bin", observed=True).agg(
        Predicted_PD=("pit_pd", "mean"), Observed_Default_Rate=("observed_default", "mean"),
        Accounts=("pit_pd", "count"),
    ).reset_index()
    return out


def ltv_band(series: pd.Series) -> pd.Series:
    """Create readable, non-overlapping LTV bands."""
    return pd.cut(series, bins=[-np.inf, 60, 80, 90, 100, np.inf],
                  labels=["<=60%", "61-80%", "81-90%", "91-100%", "Above 100%"])


def reconcile_totals(ifrs9: pd.DataFrame, basel: pd.DataFrame, grade: pd.DataFrame) -> dict[str, bool]:
    """Check stage, grade and Basel aggregates against portfolio totals."""
    stage_ead = float(ifrs9.groupby("stage")["ead"].sum().sum())
    grade_ead = float(grade["EAD"].sum())
    stage_ecl = float(ifrs9.groupby("stage")["weighted_ecl"].sum().sum())
    grade_ecl = float(grade["IFRS9_ECL"].sum())
    basel_rwa = float(basel["rwa"].sum())
    grade_rwa = float(grade["RWA"].sum())
    basel_capital = float(basel["capital_requirement"].sum())
    grade_capital = float(grade["Basel_Capital"].sum())
    return {
        "Stage EAD": np.isclose(stage_ead, float(ifrs9["ead"].sum())),
        "Grade EAD": np.isclose(grade_ead, float(ifrs9["ead"].sum())),
        "Stage ECL": np.isclose(stage_ecl, float(ifrs9["weighted_ecl"].sum())),
        "Grade ECL": np.isclose(grade_ecl, float(ifrs9["weighted_ecl"].sum())),
        "Basel RWA": np.isclose(basel_rwa, grade_rwa),
        "Basel capital": np.isclose(basel_capital, grade_capital),
    }


def scenario_sensitivity(df: pd.DataFrame, config: dict, weights: Iterable[float]) -> pd.DataFrame:
    """Recalculate weighted ECL for a range of Downside weights.

    Base and Upside weights are retained in proportion as the Downside weight is
    varied, while the three weights remain non-negative and sum to one.
    """
    from src.ifrs9_ecl import calculate_loan_ecl

    original = {name: float(value) for name, value in config["scenarios"]["weights"].items()}
    non_downside = original["Base"] + original["Upside"]
    rows: list[dict[str, object]] = []
    for downside in weights:
        downside = float(downside)
        if not 0.0 <= downside <= 1.0:
            raise ValueError("Downside sensitivity weight must be within [0, 1]")
        remaining = 1.0 - downside
        if non_downside:
            base = remaining * original["Base"] / non_downside
            upside = remaining * original["Upside"] / non_downside
        else:
            base = remaining * 0.5
            upside = remaining * 0.5
        scenario_config = deepcopy(config)
        scenario_config["scenarios"]["weights"] = {
            "Base": base, "Upside": upside, "Downside": downside,
        }
        result = calculate_loan_ecl(df, scenario_config)
        rows.append({"Downside Weight": downside, "Weighted ECL": float(result["weighted_ecl"].sum())})
    return pd.DataFrame(rows)


def monitoring_summary(monitoring: pd.DataFrame, auc: float, gini: float, brier: float,
                      amber: float, red: float) -> pd.DataFrame:
    """Create a status table for display and export; PSI thresholds come from YAML."""
    overall_psi = float(monitoring["psi"].mean())
    if overall_psi < amber:
        psi_status = "Green"
    elif overall_psi <= red:
        psi_status = "Amber"
    else:
        psi_status = "Red"
    return pd.DataFrame([
        {"Monitoring Metric": "Overall PSI", "Value": overall_psi,
         "Threshold": f"< {amber:.2f}; ≤ {red:.2f} Amber", "Status": psi_status},
        {"Monitoring Metric": "Feature PSI range", "Value": float(monitoring["psi"].max()),
         "Threshold": f"Amber {amber:.2f}; Red {red:.2f}", "Status": monitoring["status"].value_counts().idxmax()},
        {"Monitoring Metric": "Maximum KS", "Value": float(monitoring["ks_statistic"].max()),
         "Threshold": "No universal threshold configured", "Status": "Refer to review"},
        {"Monitoring Metric": "ROC-AUC", "Value": auc,
         "Threshold": "No universal threshold configured", "Status": "Refer to review"},
        {"Monitoring Metric": "Gini", "Value": gini,
         "Threshold": "No universal threshold configured", "Status": "Refer to review"},
        {"Monitoring Metric": "Brier score", "Value": brier,
         "Threshold": "No universal threshold configured", "Status": "Refer to review"},
    ])


def filter_portfolio(
    portfolio: pd.DataFrame,
    credit_grades: Iterable[str] | None = None,
    stages: Iterable[int] | None = None,
    ltv_bands: Iterable[str] | None = None,
    regions: Iterable[str] | None = None,
    pd_range: tuple[float, float] = (0.0, 1.0),
    ead_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Apply portfolio explorer filters consistently and without mutating inputs."""
    filtered = portfolio.copy()
    filtered["LTV Band"] = ltv_band(filtered["ltv"])

    if credit_grades:
        filtered = filtered.loc[filtered["credit_grade"].isin(list(credit_grades))]
    if stages:
        filtered = filtered.loc[filtered["stage"].isin(list(stages))]
    if ltv_bands:
        filtered = filtered.loc[filtered["LTV Band"].astype(str).isin(list(ltv_bands))]
    if regions:
        filtered = filtered.loc[filtered["region"].isin(list(regions))]

    pd_low, pd_high = pd_range
    filtered = filtered.loc[filtered["pit_pd"].between(float(pd_low), float(pd_high))]
    if ead_range is not None:
        ead_low, ead_high = ead_range
        filtered = filtered.loc[filtered["ead"].between(float(ead_low), float(ead_high))]
    return filtered


def portfolio_explorer_summary(filtered: pd.DataFrame) -> dict[str, float | int]:
    """Calculate KPI values for a filtered portfolio snapshot."""
    return {
        "Accounts": int(len(filtered)),
        "Filtered EAD": float(filtered["ead"].sum()),
        "Filtered ECL": float(filtered["weighted_ecl"].sum()),
        "Average PIT PD": float(filtered["pit_pd"].mean()) if len(filtered) else 0.0,
        "Average LGD": (
            float(filtered["downturn_lgd_after_floor"].mean())
            if len(filtered) and "downturn_lgd_after_floor" in filtered
            else 0.0
        ),
    }
