"""Reproducible command-line pipeline for all synthetic portfolio outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data_generator import generate_mortgages, generate_drifted_snapshot
from .ifrs9_ecl import load_config, calculate_loan_ecl, portfolio_summary
from .basel_irb import calculate_basel_capital
from .monitoring_drift import calculate_monitoring, roc_auc_gini, brier_score, grade_calibration, build_html_report


def run_pipeline(workspace: str | Path = ".") -> dict:
    root = Path(workspace)
    config = load_config(root / "config.yaml")
    baseline = generate_mortgages(config["n_loans"], config["seed"])
    drifted = generate_drifted_snapshot(baseline, config["seed"] + 1)

    loan_ecl = calculate_loan_ecl(baseline, config)
    summary = portfolio_summary(loan_ecl)
    basel = calculate_basel_capital(baseline, config)

    features = ["ltv", "ead", "pit_pd"]
    monitoring = calculate_monitoring(baseline, drifted, features, config)
    auc, gini = roc_auc_gini(drifted["observed_default"].to_numpy(), drifted["pit_pd"].to_numpy())
    brier = brier_score(drifted["observed_default"].to_numpy(), drifted["pit_pd"].to_numpy())
    calibration = grade_calibration(drifted)
    report = build_html_report(monitoring, calibration, auc, gini, brier)

    output = root / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    loan_ecl.to_csv(output / "loan_ecl.csv", index=False)
    summary.to_csv(output / "ecl_summary.csv", index=False)
    basel.to_csv(output / "basel_capital.csv", index=False)
    monitoring.to_csv(output / "monitoring.csv", index=False)
    calibration.to_csv(output / "calibration.csv", index=False)
    (output / "monitoring_report.html").write_text(report, encoding="utf-8")
    metadata = {
        "n_loans": len(baseline), "auc": auc, "gini": gini, "brier": brier,
        "total_weighted_ecl": float(loan_ecl["weighted_ecl"].sum()),
        "total_ead": float(loan_ecl["ead"].sum()),
    }
    (output / "pipeline_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic IFRS 9 / Basel education pipeline")
    parser.add_argument("--workspace", default=".", help="Repository root")
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.workspace), indent=2))


if __name__ == "__main__":
    main()
