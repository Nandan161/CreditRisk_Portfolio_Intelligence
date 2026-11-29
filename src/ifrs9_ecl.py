"""Illustrative accounting ECL calculations, kept separate from regulatory capital."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    validate_scenario_weights(config)
    return config


def validate_scenario_weights(config: Mapping[str, Any]) -> None:
    weights = config["scenarios"]["weights"]
    if any(value < 0 for value in weights.values()):
        raise ValueError("Scenario weights must be non-negative")
    if set(weights) != {"Base", "Upside", "Downside"}:
        raise ValueError("Weights must define Base, Upside and Downside")
    total = float(sum(weights.values()))
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Scenario weights must sum exactly to one; got {total}")


def assign_stage(df: pd.DataFrame, config: Mapping[str, Any]) -> pd.Series:
    """Apply precedence: Stage 3, then Stage 2, otherwise Stage 1."""
    s = config["staging"]
    stage = pd.Series(1, index=df.index, dtype=np.int64)
    stage[(df["dpd"] >= s["stage2_dpd_days"]) |
          (df["pit_pd"] / df["origination_pd"] >= s["stage2_pd_ratio"]) |
          ((df["pit_pd"] - df["origination_pd"]).abs() >= s["stage2_absolute_pd_increase"])] = 2
    stage[df["dpd"] >= s["stage3_dpd_days"]] = 3
    return stage


def _macro_pit_pd(pit_pd: np.ndarray, scenario: Mapping[str, float], macro: Mapping[str, float]) -> np.ndarray:
    z = norm.ppf(np.clip(pit_pd, 1e-6, 1 - 1e-6))
    z += scenario["unemployment_delta_pp"] * macro["probit_unemployment_per_pp"]
    z += scenario["hpi_delta_pct"] * macro["probit_hpi_per_pct"]
    return np.clip(norm.cdf(z), 1e-6, 0.999999)


def _scenario_lgd(scenario: Mapping[str, float], macro: Mapping[str, float]) -> np.ndarray:
    lgd = (macro["base_lgd"]
           + scenario["hpi_delta_pct"] * macro["lgd_hpi_sensitivity_per_pct"]
           + scenario["lgd_delta"] * macro["lgd_delta_sensitivity"])
    return np.clip(lgd, macro["lgd_floor"], macro["lgd_cap"])


def calculate_loan_ecl(df: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Calculate loan/scenario/weighted illustrative accounting ECL.

    Stage 3 uses a transparent point-in-time proxy: LGD × EAD discounted one
    period, not a claim that it is the full IFRS 9 cash-shortfall method.
    """
    validate_scenario_weights(config)
    work = df.copy()
    work["stage"] = assign_stage(work, config)
    macro = config["macro"]
    term_multipliers = np.asarray(macro["term_lgd_multipliers"], dtype=float)

    scenario_columns: dict[str, np.ndarray] = {}
    for name, scenario in config["scenarios"].items():
        if name == "weights":
            continue
        pit = _macro_pit_pd(work["pit_pd"].to_numpy(), scenario, macro)
        lgd = _scenario_lgd(scenario, macro)
        ead = work["ead"].to_numpy()
        eir = work["eir"].to_numpy()
        horizon = np.where(work["stage"].to_numpy() == 1, 1,
                           work["remaining_term"].to_numpy())
        ecl = np.zeros(len(work), dtype=float)

        stage3 = work["stage"].to_numpy() == 3
        ecl[stage3] = lgd * ead[stage3] / (1.0 + eir[stage3])

        active = ~stage3
        for i in np.flatnonzero(active):
            horizon_i = int(horizon[i])
            survival = 1.0
            cash_shortfall = 0.0
            for year in range(1, horizon_i + 1):
                idx = min(year - 1, len(term_multipliers) - 1)
                conditional_pd = np.clip(pit[i], 1e-6, 0.999999)
                marginal_pd = survival * conditional_pd
                cash_shortfall += marginal_pd * lgd * term_multipliers[idx] * ead[i] / ((1.0 + eir[i]) ** year)
                survival *= 1.0 - conditional_pd
            ecl[i] = cash_shortfall
        scenario_columns[f"ecl_{name.lower()}"] = ecl

    result = work.copy()
    for name, values in scenario_columns.items():
        result[name] = values
    weights = config["scenarios"]["weights"]
    result["weighted_ecl"] = sum(weights[name] * result[f"ecl_{name.lower()}"].to_numpy() for name in ["Base", "Upside", "Downside"])
    if not np.isfinite(result["weighted_ecl"].to_numpy()).all() or (result["weighted_ecl"] < 0).any():
        raise ValueError("Calculated ECL must be finite and non-negative")
    return result


def portfolio_summary(loan_ecl: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total ECL, EAD and ECL/EAD by grade and stage."""
    out = loan_ecl.groupby(["credit_grade", "stage"], observed=True).agg(
        ead=("ead", "sum"), weighted_ecl=("weighted_ecl", "sum"),
        base_ecl=("ecl_base", "sum"), upside_ecl=("ecl_upside", "sum"),
        downside_ecl=("ecl_downside", "sum"), loan_count=("loan_id", "count"))
    out["ecl_to_ead"] = out["weighted_ecl"] / out["ead"].replace(0, np.nan)
    return out.reset_index()
