"""Deterministic synthetic mortgage data for educational portfolio analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


REGIONS = ["London", "South East", "Midlands", "North", "Scotland", "Wales"]
PRODUCTS = ["Fixed 2Y", "Fixed 5Y", "Tracker", "Standard Variable"]
GRADES = ["A", "B", "C", "D", "E", "F"]


def generate_mortgages(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible UK-style residential mortgage snapshot.

    This is wholly synthetic and contains no customer or bank data.
    """
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    loan_id = np.arange(1, n + 1, dtype=np.int64)
    ltv = np.clip(rng.normal(72.0, 13.0, n), 25.0, 105.0)
    property_value = np.clip(rng.lognormal(np.log(325_000), 0.35, n), 80_000, 1_500_000)
    ead = np.clip(property_value * ltv / 100 * rng.uniform(0.82, 1.02, n), 20_000, 1_500_000)

    ltv_risk = (ltv - 72.0) / 30.0
    orig_pd = np.clip(rng.beta(2.0, 48.0, n) * 1.6 + ltv_risk * 0.008, 0.0003, 0.25)
    pit_pd = np.clip(orig_pd + rng.normal(0.002, 0.008, n) + np.maximum(ltv - 85, 0) * 0.0007, 0.0003, 0.30)
    ttc_pd = np.clip(0.75 * orig_pd + 0.25 * np.mean(orig_pd) + rng.normal(0.0, 0.002, n), 0.0003, 0.25)

    # Grade is ordinal; weaker grades are assigned higher TTC PD.
    cut = np.quantile(ttc_pd, [0.55, 0.75, 0.88, 0.95, 0.985])
    grade_idx = np.searchsorted(cut, ttc_pd, side="right")
    grade = np.asarray(GRADES)[grade_idx]

    dpd = np.where(rng.random(n) < 0.025, rng.integers(30, 120, n), rng.integers(0, 30, n))
    dpd = np.asarray(dpd, dtype=np.int64)
    remaining_term = rng.integers(3, 31, n)
    eir = np.clip(rng.normal(0.043, 0.009, n), 0.015, 0.09)

    region = rng.choice(REGIONS, n, p=[0.28, 0.22, 0.20, 0.16, 0.08, 0.06])
    product = rng.choice(PRODUCTS, n, p=[0.40, 0.30, 0.20, 0.10])

    default_probability = np.clip(pit_pd * (0.45 + 0.55 * (ltv / 100)) * (1 + 0.9 * (dpd >= 30)), 0.0003, 0.70)
    observed_default = rng.binomial(1, default_probability).astype(np.int64)

    df = pd.DataFrame({
        "loan_id": loan_id,
        "origination_pd": orig_pd,
        "pit_pd": pit_pd,
        "ttc_pd": ttc_pd,
        "ltv": ltv,
        "ead": ead,
        "property_value": property_value,
        "dpd": dpd,
        "remaining_term": remaining_term,
        "eir": eir,
        "region": region,
        "product_type": product,
        "credit_grade": grade,
        "observed_default": observed_default,
    })
    validate_mortgages(df)
    return df


def generate_drifted_snapshot(baseline: pd.DataFrame, seed: int = 43) -> pd.DataFrame:
    """Apply controlled covariate shift and grade-concentrated outcome shift."""
    rng = np.random.default_rng(seed)
    df = baseline.copy()
    df["ltv"] = np.clip(df["ltv"] * rng.uniform(1.03, 1.08, len(df)) + rng.normal(2.0, 1.0, len(df)), 25.0, 110.0)
    df["ead"] = np.clip(df["ead"] * rng.normal(1.04, 0.025, len(df)), 20_000, 1_500_000)
    df["pit_pd"] = np.clip(df["pit_pd"] * rng.uniform(1.10, 1.35, len(df)) + rng.normal(0.001, 0.002, len(df)), 0.0003, 0.60)

    weak = df["credit_grade"].isin(["D", "E", "F"]).to_numpy()
    probability = np.clip(df["observed_default"] * 0.0 + df["pit_pd"] * (0.55 + 0.30 * weak), 0.0003, 0.75)
    df["observed_default"] = rng.binomial(1, probability).astype(np.int64)
    validate_mortgages(df)
    return df


def validate_mortgages(df: pd.DataFrame) -> None:
    """Assert required ranges and unique, binary identifiers/outcomes."""
    if df["loan_id"].duplicated().any():
        raise ValueError("loan_id values must be unique")
    for col in ["origination_pd", "pit_pd", "ttc_pd"]:
        if not df[col].between(0.0, 1.0).all():
            raise ValueError(f"{col} must be in [0, 1]")
    if not df["ltv"].between(0.0, 150.0).all():
        raise ValueError("ltv must be in [0, 150]")
    if not df["ead"].ge(0).all() or not df["property_value"].ge(0).all():
        raise ValueError("ead and property_value must be non-negative")
    if not df["observed_default"].isin([0, 1]).all():
        raise ValueError("observed_default must be binary")
