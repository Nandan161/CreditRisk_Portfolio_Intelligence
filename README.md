# IFRS 9 / Basel Educational Portfolio Engine

An interview-ready, production-style educational Python project for 10,000 deterministic synthetic UK-style residential mortgage exposures. It contains **illustrative accounting ECL, simplified regulatory-capital formulas and model monitoring**. It is 100% synthetic and uses fixed seeds.

> This project is not regulatory-compliant, audit-approved, production-ready for financial booking, or an official Basel or IFRS 9 calculator. Macro sensitivities, LGD assumptions, term structures and simplifications are illustrative.

## Architecture

- `src/data_generator.py`: deterministic baseline and drifted mortgage snapshots.
- `src/ifrs9_ecl.py`: staged illustrative accounting ECL and YAML scenarios.
- `src/basel_irb.py`: simplified residential-mortgage ASRF capital proxy.
- `src/monitoring_drift.py`: PSI/CSI, KS, AUC/Gini, Brier and calibration evidence.
- `src/pipeline.py`: reproducible end-to-end CSV/HTML pipeline.
- `app.py`: three-tab Streamlit dashboard.
- `config.yaml`: seeds, staging, scenarios, macro, LGD and Basel assumptions.
- `tests/`: unit and end-to-end pytest coverage.

## Accounting ECL formula

For each scenario and active loan:

- macro PIT conditioning uses an illustrative probit shift:
  `Phi^-1(PIT) + unemployment_delta × coefficient + HPI_delta × coefficient`
- marginal annual default: `survival(t-1) × conditional PD(t)`
- `ECL = Σ marginal_PD(t) × LGD(t) × EAD / (1 + EIR)^t`
- Stage 1 horizon: 12 months.
- Stage 2 horizon: remaining lifetime (remaining term, capped conceptually by the supplied term table).
- weighted ECL: sum of scenario ECL × non-negative scenario weight.

Stage 3 precedence: DPD ≥ 90. Stage 2: DPD ≥ 30 OR PIT/origination ≥ 2 OR absolute PIT minus origination increase ≥ 0.015. Stage 1 otherwise.

**Stage 3 simplification:** this engine uses LGD × EAD discounted one period as a point-in-time defaulted-asset proxy. It is not the full IFRS 9 cash-shortfall method and must not be interpreted as a complete accounting treatment.

## Basel proxy formula

For TTC PD after the configurable floor and downturn LGD after its floor:

`K = LGD_downturn × Φ((Φ^-1(PD_TTC) + √R × Φ^-1(0.999)) / √(1-R)) - PD_TTC × LGD_downturn`

- expected loss = PD × LGD × EAD
- UL capital requirement = K × EAD
- RWA = K × 12.5 × EAD

The implementation keeps accounting ECL and regulatory capital conceptually separate. Jurisdictional rules, maturity adjustments, eligibility criteria, exposure-class data, asset correlation granularity and other regulatory refinements are omitted. The R=0.15 value is illustrative.

## Monitoring formulas

PSI compares baseline and current proportions for baseline quantile bins with epsilon smoothing:
`Σ (current_share - baseline_share) × ln(current_share / baseline_share)`.

- Green: PSI < 0.10
- Amber: 0.10 ≤ PSI ≤ 0.25
- Red: PSI > 0.25

CSI uses the same baseline-bin framework and smoothing, per feature. KS is a two-sample statistic. AUC uses Mann-Whitney pair counting; Gini = 2×AUC−1. Brier score is mean squared predicted-probability error.

AUC/Gini measure discrimination, while Brier and observed-to-expected analysis address calibration. Grade binomial p-values average grade PD and approximate heterogeneous-loan portfolios. Poisson-binomial calculations or approved portfolio backtesting are preferable in production.

## Quickstart

Run from the repository root with Python 3.10 or newer:

```powershell
# Create and activate an isolated environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade the installer and install pinned project dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Verify, run the pipeline, and launch the dashboard
python -m pytest -v
python -m src.pipeline
python -m streamlit run app.py
```

On macOS/Linux, activate the environment with `source .venv/bin/activate` and use the same `python -m` commands. `requirements.txt` is the single dependency installation source for the project.

## Outputs and reproducibility

All generated datasets and scenarios use fixed seeds. Configuration is validated; weights must be non-negative and sum exactly to one within numerical tolerance. Invalid PD, LGD, confidence and R inputs fail loudly. Scenario calculations hold no hidden global state. Deterministic datasets may be cached by the dashboard; scenario-dependent calculations are not cached.

## Validation evidence

Executed on Python 3.13.1 / Windows in this workspace:

- `c:/python313/python.exe -m pytest -v` — 13 tests collected and passed.
- `c:/python313/python.exe -m src.pipeline` — completed successfully and generated 10,000-loan outputs; weighted ECL was GBP 63,288,757.79342403.
- `c:/python313/python.exe -m streamlit run app.py --server.headless true --server.port 8501` — launched; HTTP request returned status 200.
- Verified non-empty pipeline CSV/HTML/JSON artifacts in `outputs/`.
- Monitoring evidence produced at least one Amber feature (LTV PSI 0.187228).

## Interview discussion points

- Conceptual distinction between accounting ECL and regulatory capital.
- Staging precedence, significance criteria and scenario weighting.
- Marginal PD conversion, survival, discounting and lifetime horizon assumptions.
- Why Stage 3 cash shortfalls require a more complete implementation than a simplified proxy.
- PSI versus CSI, distribution shift versus model discrimination/calibration.
- ASRF monotonicity, floors, uncertainty and omitted jurisdictional requirements.
- Exact two-sided grade binomial testing limitations and Poisson-binomial alternatives.
- Synthetic-data reproducibility, validation, testability and model-risk caveats.
