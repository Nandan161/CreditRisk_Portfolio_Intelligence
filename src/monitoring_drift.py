"""From-scratch PSI, CSI, KS, discrimination and calibration monitoring."""
from __future__ import annotations

import base64
import html

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def quantile_bins(baseline: np.ndarray, n_bins: int = 10) -> np.ndarray:
    values = np.asarray(baseline, dtype=float)
    edges = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return np.array([values.min() - 1.0, values.max() + 1.0])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def distribution_shift(baseline: np.ndarray, current: np.ndarray, edges: np.ndarray, epsilon: float = 1e-6) -> tuple[float, np.ndarray, np.ndarray]:
    base_counts = np.histogram(baseline, bins=edges)[0].astype(float)
    curr_counts = np.histogram(current, bins=edges)[0].astype(float)
    epsilon = float(epsilon)
    base_prop = np.clip(base_counts / base_counts.sum(), epsilon, None)
    curr_prop = np.clip(curr_counts / curr_counts.sum(), epsilon, None)
    base_prop /= base_prop.sum()
    curr_prop /= curr_prop.sum()
    psi = float(np.sum((curr_prop - base_prop) * np.log(curr_prop / base_prop)))
    return psi, base_prop, curr_prop


def psi_status(psi: float, amber: float = 0.10, red: float = 0.25) -> str:
    if psi < amber:
        return "Green"
    if psi <= red:
        return "Amber"
    return "Red"


def calculate_monitoring(baseline: pd.DataFrame, drifted: pd.DataFrame, features: list[str], config: dict) -> pd.DataFrame:
    """Calculate PSI/CSI and two-sample KS; CSI is per feature against baseline bins."""
    c = config["monitoring"]
    rows = []
    for feature in features:
        edges = quantile_bins(baseline[feature].to_numpy(), c["bins"])
        psi, base_prop, curr_prop = distribution_shift(baseline[feature].to_numpy(), drifted[feature].to_numpy(), edges, c["epsilon"])
        ks = float(ks_2samp(baseline[feature].to_numpy(), drifted[feature].to_numpy()).statistic)
        csi = float(np.sum(np.abs(curr_prop - base_prop)))
        rows.append({"feature": feature, "psi": psi, "csi": csi, "status": psi_status(psi, c["psi_amber"], c["psi_red"]),
                     "ks_statistic": ks, "baseline_mean": float(baseline[feature].mean()),
                     "drifted_mean": float(drifted[feature].mean())})
    return pd.DataFrame(rows)


def roc_auc_gini(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """AUC via the pairwise/Mann-Whitney interpretation, from scratch."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    positives = s[y == 1]
    negatives = s[y == 0]
    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError("ROC-AUC requires both outcome classes")
    n_pos = len(positives)
    n_neg = len(negatives)
    wins = np.sum(positives[:, None] > negatives[None, :])
    ties = np.sum(positives[:, None] == negatives[None, :])
    auc = float((wins + 0.5 * ties) / (n_pos * n_neg))
    return auc, 2.0 * auc - 1.0


def brier_score(y_true: np.ndarray, predicted: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Predicted probabilities must be finite and in [0, 1]")
    return float(np.mean((p - y) ** 2))


def grade_calibration(df: pd.DataFrame) -> pd.DataFrame:
    """Grade O/E table with exact two-sided binomial approximation.

    Uses each grade's average PD; this ignores heterogeneous loan PDs. A
    Poisson-binomial or approved portfolio backtesting approach is preferable.
    """
    from scipy.stats import binom
    rows = []
    for grade, g in df.groupby("credit_grade"):
        n = len(g)
        observed = int(g["observed_default"].sum())
        predicted = float(g["pit_pd"].clip(0, 1).sum())
        avg_pd = float(g["pit_pd"].mean())
        p_value = float(2 * min(binom.cdf(observed, n, avg_pd), 1.0 - binom.cdf(observed - 1, n, avg_pd)))
        p_value = min(p_value, 1.0)
        oe = observed / predicted if predicted > 0 else np.inf
        rows.append({"credit_grade": str(grade), "n_loans": n, "observed_defaults": observed,
                     "expected_defaults": predicted, "observed_to_expected": oe,
                     "average_predicted_pd": avg_pd, "binomial_p_value": p_value})
    return pd.DataFrame(rows).sort_values("credit_grade")


def build_html_report(monitoring: pd.DataFrame, calibration: pd.DataFrame, auc: float, gini: float, brier: float) -> str:
    """Generate a self-contained HTML report with SVG bar charts and caveats."""
    def bars(title: str, labels: list[str], values: list[float], color: str) -> str:
        width, height = 700, 240
        mx = max(values + [1e-9])
        parts = [f'<h3>{html.escape(title)}</h3><svg width="700" height="240" viewBox="0 0 {width} {height}">']
        for i, (lab, val) in enumerate(zip(labels, values)):
            y = 30 + i * 28
            bw = 520 * val / mx
            parts.append(f'<text x="0" y="{y+12}" font-size="12">{html.escape(lab)}</text>')
            parts.append(f'<rect x="150" y="{y}" width="{bw:.1f}" height="18" fill="{color}"/>')
            parts.append(f'<text x="{680 if bw < 520 else 660}" y="{y+13}" font-size="12">{val:.4f}</text>')
        parts.append("</svg>")
        return "".join(parts)

    psi_chart = bars("Feature PSI", monitoring["feature"].tolist(), monitoring["psi"].tolist(), "#2563eb")
    cal_labels = calibration["credit_grade"].tolist()
    cal_values = calibration["observed_to_expected"].replace(np.inf, 0).tolist()
    cal_chart = bars("Observed / Expected Defaults", cal_labels, cal_values, "#dc2626")
    monitor_table = monitoring.to_html(index=False, classes="table")
    cal_table = calibration.to_html(index=False, classes="table", float_format=lambda x: f"{x:.4f}")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Synthetic Monitoring Report</title>
<style>body{{font-family:Segoe UI,Arial;margin:40px;color:#1f2937}}.table{{border-collapse:collapse}}th,td{{border:1px solid #d1d5db;padding:6px}}th{{background:#e5e7eb}}.cards{{display:flex;gap:20px}}.card{{border:1px solid #d1d5db;padding:15px;border-radius:8px}}</style></head><body>
<h1>Illustrative Baseline vs Drifted Monitoring</h1><p>100% synthetic educational evidence. Not regulatory or audit approved.</p>
<div class="cards"><div class="card"><b>AUC</b><br>{auc:.4f}</div><div class="card"><b>Gini</b><br>{gini:.4f}</div><div class="card"><b>Brier</b><br>{brier:.4f}</div></div>
{psi_chart}{cal_chart}<h2>Shift metrics</h2>{monitor_table}<h2>Calibration</h2>{cal_table}
<p><b>Interpretation:</b> AUC/Gini measure discrimination; Brier and observed-to-expected analysis address calibration. PSI thresholds are Green &lt;0.10, Amber 0.10–0.25, and Red &gt;0.25.</p>
<p><b>Caveat:</b> Grade binomial p-values use average grade PD and are only an approximation for heterogeneous loan PDs. Prefer Poisson-binomial or approved portfolio backtesting in production. These are simplified illustrative macro, LGD and term assumptions.</p>
</body></html>"""
