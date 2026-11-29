"""Simplified illustrative residential-mortgage ASRF capital calculations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_basel_capital(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply a deliberately simplified formula; jurisdictional refinements omitted."""
    c = config["basel"]
    r = float(c["r"])
    z = float(c["confidence_level"])
    if not 0 < r < 1:
        raise ValueError("Basel R must be strictly between zero and one")
    if not 0 < z < 1:
        raise ValueError("Basel confidence level must be strictly between zero and one")

    pd_ttc = np.clip(df["ttc_pd"].to_numpy(dtype=float), float(c["pd_floor"]), 1.0 - 1e-9)
    # Illustrative downturn LGD proxy: configurable floor plus no additional jurisdictional data.
    base_lgd = float(config["macro"]["base_lgd"])
    lgd_downturn = np.clip(base_lgd * np.ones(len(df)), float(c["downturn_lgd_floor"]), 1.0)
    ead = df["ead"].to_numpy(dtype=float)
    if (ead < 0).any():
        raise ValueError("EAD must be non-negative")

    quantile = norm.ppf(z)
    k = lgd_downturn * norm.cdf(
        (norm.ppf(pd_ttc) + np.sqrt(r) * quantile) / np.sqrt(1.0 - r)
    ) - pd_ttc * lgd_downturn
    k = np.clip(k, 0.0, 1.0)

    out = df.copy()
    out["ttc_pd_after_floor"] = pd_ttc
    out["downturn_lgd_after_floor"] = lgd_downturn
    out["expected_loss"] = pd_ttc * lgd_downturn * ead
    out["capital_requirement"] = k * ead
    out["k"] = k
    out["rwa"] = k * float(c["capital_multiplier"]) * ead
    if not np.isfinite(out[["expected_loss", "capital_requirement", "rwa"]].to_numpy()).all():
        raise ValueError("Basel outputs must be finite")
    if (out[["expected_loss", "capital_requirement", "rwa"]] < 0).any().any():
        raise ValueError("Basel outputs must be non-negative")
    return out


def validate_basel_monotonicity(config: dict) -> bool:
    """Basic sanity check that PD and LGD floors and formula remain monotonic."""
    sample = pd.DataFrame({
        "ttc_pd": [0.001, 0.01, 0.05, 0.10],
        "ead": [100_000.0] * 4,
    })
    out = calculate_basel_capital(sample, config)
    return bool(out["k"].is_monotonic_increasing)
