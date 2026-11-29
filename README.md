# CreditRisk Portfolio Intelligence

## IFRS 9 / Basel Educational Portfolio Engine

An interview-ready, production-style educational Python project for 10,000 deterministic synthetic UK-style residential mortgage exposures. It contains **illustrative accounting ECL, simplified regulatory-capital formulas and model monitoring**. It is 100% synthetic and uses fixed seeds.

> This project is not regulatory-compliant, audit-approved, production-ready for financial booking, or an official Basel or IFRS 9 calculator. Macro sensitivities, LGD assumptions, term structures and simplifications are illustrative.

## What this project is

This repository is a reproducible learning portfolio that demonstrates how credit-risk concepts can be connected from raw exposure data through two distinct analytical outputs:

1. **Accounting expected credit loss (ECL)** for financial reporting under IFRS 9.
2. **Simplified regulatory capital and risk-weighted assets (RWA)** for an illustrative Basel-style mortgage calculation.

It also demonstrates model-monitoring techniques for a baseline and a drifted portfolio snapshot. The project is designed to help students, analysts and interview candidates understand credit-risk engineering rather than provide a real model for reporting or capital allocation.

The implementation is modular, typed, tested and exposed through both a command-line pipeline and an interactive Streamlit dashboard. Every random result is seeded. No customer records, bank information, proprietary parameters or paid services are used.

## Why this project exists

A credit-risk system is more than a PD formula. A useful implementation needs:

- synthetic but realistic exposure data;
- explicit staging and scenario logic;
- annual and lifetime probability conversions;
- discounting and exposure aggregation;
- separation between accounting and regulatory measures;
- configuration validation;
- model-performance and distribution-monitoring evidence;
- reproducible unit and end-to-end tests;
- clear assumptions and limitations.

This project exists to demonstrate those areas in one small, auditable portfolio. It also provides a practical interview discussion around IFRS 9, mortgage credit risk, regulatory capital, model validation and Python engineering.

## IFRS, IFRS 9 and the IFRS 9 / Basel distinction

### What are IFRS?

**International Financial Reporting Standards (IFRS)** are accounting standards used to prepare general-purpose financial statements. IFRS 9 is the financial-instrument standard covering classification, measurement, impairment and hedge accounting. It is distinct from banking regulation.

### What is IFRS 9 impairment?

IFRS 9 generally requires an entity to recognize an allowance for credit losses. The allowance is based on the current estimate of expected credit losses rather than waiting only for a loss event. Depending on credit deterioration, the entity assigns an exposure to:

- **Stage 1:** 12-month ECL;
- **Stage 2:** lifetime ECL;
- **Stage 3:** credit-impaired lifetime ECL treatment.

In the real standards and implementation frameworks, effective interest, contractual cash flows, forward-looking scenarios, probability-weighted outcomes, significant-increase-in-credit-risk criteria and other judgement areas require more detail. This project implements a deliberately simplified educational interpretation.

### What is Basel?

**Basel** refers to internationally developed banking regulatory capital standards and supervisory guidance. A bank calculates required capital and risk-weighted assets for many risks, including credit risk. The Basel internal-ratings-based (IRB) approach may use TTC PD, downturn LGD, exposure at default and a simplified ASRF capital formula.

Basel is a regulatory measure. It does not represent the accounting ECL that is recorded in financial statements. The same default or exposure information can therefore appear in both calculations, but the purposes, time horizons, assumptions and outputs differ.

## Key terminology

| Term | Meaning |
|---|---|
| **EAD** | Exposure at default: the estimated exposure amount at the time of default. |
| **PD** | Probability of default: the chance that an exposure defaults over a specified period. |
| **PIT PD** | Point-in-time PD: estimated probability reflecting the current economic and credit cycle. |
| **TTC PD** | Through-the-cycle PD: intended to be less sensitive to short-term economic fluctuations than PIT PD. |
| **LGD** | Loss given default: the proportion of EAD estimated as lost after recoveries and costs. |
| **EL** | Expected loss: commonly approximated as `PD × LGD × EAD`. |
| **ECL** | IFRS 9 expected credit loss: probability-weighted accounting loss estimate. |
| **K** | Capital requirement factor per unit of EAD in the simplified ASRF formula. |
| **RWA** | Risk-weighted assets: K multiplied by a Basel multiplier and EAD. |
| **R** | Asset correlation used in the simplified ASRF formula. |
| **Confidence level** | Quantile of the modelled loss distribution, illustrative 99.9% in this project. |
| **ASRF** | Asymptotic single-risk-factor model used by simplified IRB credit-risk formulas. |
| **SICR** | Significant increase in credit risk: the IFRS 9 criterion that can cause migration to Stage 2. |
| **DPD** | Days past due: number of days a payment obligation is overdue. |
| **LTV** | Loan-to-value ratio: loan or exposure amount divided by property value. |
| **HPI** | House price index: used here only as an illustrative macroeconomic variable. |
| **EIR** | Effective interest rate: used as an illustrative annual discount rate. |
| **Conditional PD** | Annual probability of default in a period, conditional on survival to its start. |
| **Marginal PD** | Probability of first default in a specific year: survival probability × conditional PD. |
| **Survival probability** | Probability of not having defaulted before the start of or during earlier periods. |
| **Scenario weight** | Probability or judgement weight assigned to an economic scenario. |
| **PSI** | Population Stability Index: baseline-versus-current feature distribution shift. |
| **CSI** | Characteristic Stability Index: PSI calculated for an individual feature. |
| **KS statistic** | Kolmogorov-Smirnov statistic: maximum difference between two empirical distributions. |
| **AUC** | Area under the ROC curve: rank discrimination between defaulters and non-defaulters. |
| **Gini** | Discrimination coefficient: `2 × AUC - 1`. |
| **Brier score** | Mean squared difference between predicted probabilities and binary outcomes. |
| **Observed/Expected** | Observed defaults divided by predicted or expected defaults. |

## Synthetic portfolio data

The baseline generator creates 10,000 exposures with deterministic loan IDs and synthetic fields such as:

- origination, PIT and TTC PD;
- LTV and property value;
- EAD and EIR;
- days past due and remaining term;
- region, product type and credit grade;
- binary 12-month observed default.

A second snapshot applies controlled changes to LTV, EAD and PIT PD, plus an outcome shift concentrated in weaker grades. The purpose is to demonstrate both covariate drift and calibration evidence. It is not an attempt to reproduce real UK mortgage economics.

No physical person, customer, property, bank or real institution is represented.

## Architecture

- `src/data_generator.py`: deterministic baseline and drifted mortgage snapshots.
- `src/ifrs9_ecl.py`: staged illustrative accounting ECL and YAML scenarios.
- `src/basel_irb.py`: simplified residential-mortgage ASRF capital proxy.
- `src/monitoring_drift.py`: PSI/CSI, KS, AUC/Gini, Brier and calibration evidence.
- `src/pipeline.py`: reproducible end-to-end CSV/HTML pipeline.
- `app.py`: stable Streamlit entry point.
- `credit_risk_app.py`: CreditRisk Portfolio Intelligence presentation layer and dashboard navigation.
- `src/dashboard_analytics.py`: reusable stage, grade, reconciliation and portfolio-filter aggregations.
- `src/reporting.py`: CSV metadata and Excel workbook export helpers.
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

Running `python -m src.pipeline` creates the following artifacts:

| Artifact | Contents | How to use it |
|---|---|---|
| `outputs/loan_ecl.csv` | One row per loan, stage, scenario ECL and weighted ECL | Investigate staging, loan-level concentration and scenario sensitivity. |
| `outputs/ecl_summary.csv` | Grade/stage EAD, scenario ECL and weighted ECL | Review portfolio concentration and stage migration. |
| `outputs/basel_capital.csv` | TTC PD floor, downturn LGD, EL, K, capital and RWA | Review the separate regulatory-capital proxy. |
| `outputs/monitoring.csv` | PSI, CSI, KS and mean comparison by feature | Identify distribution drift and instability. |
| `outputs/calibration.csv` | Grade-level observed defaults, expected defaults and p-values | Compare observed outcomes with predicted PD levels. |
| `outputs/monitoring_report.html` | Embedded charts, tables and caveats | Open directly in a browser or download it from Streamlit. |
| `outputs/pipeline_metadata.json` | Run summary, portfolio totals and performance metrics | Use for lightweight reproducibility and run comparison. |

## How to interpret the dashboard

The Streamlit application provides eight sidebar sections:

### 1. Executive Overview

Review total EAD, weighted IFRS 9 ECL, coverage, Basel RWA and capital, account count and Stage 1–3 exposure shares.

### 2. IFRS 9 staging

Review:

- **Weighted ECL:** scenario-probability-weighted accounting loss amount in GBP.
- **ECL/EAD:** weighted ECL relative to total exposure.
- **Stage distribution:** number of loans, EAD and ECL within each IFRS 9 stage.
- **Scenario sliders:** Base, Upside and Downside weights must sum to one; unemployment and HPI values alter the illustrative Downside macro conditioning.

A larger weighted ECL can result from weaker PIT PD, greater lifetime horizon, higher LGD, lower discounting or a larger Downside weight. It should be interpreted alongside EAD and stage migration rather than as a stand-alone profit or loss forecast.

### 3. Economic Scenario Analysis

Review Base, Upside, Downside and weighted ECL, stage-level scenario ECL and downside-weight sensitivity. Scenario weights must remain non-negative and sum to 100%; the existing macroeconomic assumptions are unchanged.

### 4. Credit Grade Analysis

Compare grade aggregates for:

- IFRS 9 weighted ECL;
- Basel expected loss;
- capital requirement `K × EAD`;
- RWA `K × 12.5 × EAD`.

These are different concepts. IFRS 9 ECL is a weighted accounting allowance across future scenarios and relevant stages. Basel expected loss and capital are regulatory measures based on TTC PD, downturn LGD and the ASRF formula. A high ECL does not automatically imply the same amount of capital or RWA.

### 5. Basel IRB Capital

Review RWA, capital requirement, average risk weight, TTC PD and downturn LGD. Grade charts and a detailed grade table show the educational ASRF proxy.

### 6. Model Monitoring

Interpret PSI status by the implemented thresholds:

- **Green:** PSI below 0.10;
- **Amber:** PSI from 0.10 to 0.25 inclusive;
- **Red:** PSI above 0.25.

CSI is a per-feature stability measure. KS shows the maximum empirical distribution separation but does not by itself explain whether predictions remain accurate. AUC/Gini assess ranking discrimination. Brier score and observed-to-expected rates assess probability calibration. The monitoring snapshot is simulated drift, not genuine out-of-time evidence.

### 7. Portfolio Explorer

Filter the synthetic portfolio by grade, stage, LTV band, region, PIT PD and EAD. KPIs, summary charts and the paginated loan table update from the same filtered DataFrame.

### 8. Reports & Downloads

Download portfolio, IFRS 9, scenario, grade/Basel and monitoring CSV reports. An Excel workbook provides separate analysis sheets plus reporting date and methodology metadata.

## How to reproduce and compare runs

1. Activate the virtual environment.
2. Install from `requirements.txt`.
3. Run pytest to verify the calculation and validation contracts.
4. Run the pipeline to regenerate every artifact.
5. Compare run metadata and CSV/HTML outputs.
6. Change only `config.yaml` or a documented function input when testing sensitivity.
7. Launch Streamlit to verify interactive controls and recalculate the results.

The generated data is deterministic for a given seed and sample size. Hidden state should not affect scenario calculations. Dashboard data caching is limited to deterministic synthetic datasets.

## Validation evidence

Executed on Python 3.13.1 / Windows in this workspace:

- `c:/python313/python.exe -m pytest -v` — 13 tests collected and passed.
- `c:/python313/python.exe -m src.pipeline` — completed successfully and generated 10,000-loan outputs; weighted ECL was GBP 63,288,757.79342403.
- `c:/python313/python.exe -m streamlit run app.py --server.headless true --server.port 8501` — launched; HTTP request returned status 200.
- Verified non-empty pipeline CSV/HTML/JSON artifacts in `outputs/`.
- Monitoring evidence produced at least one Amber feature (LTV PSI 0.187228).

These statements describe commands actually executed in the repository environment. If a dependency or operating system differs, rerun the commands before relying on the evidence.

## Caveats and limitations

### Synthetic data limitations

The exposures are generated, not sampled from real mortgages. Their distributions, correlations and defaults are intentionally simplified. The project must not be used to estimate real ECL, RWA or customer risk.

### IFRS 9 simplifications

The repository does not implement contractual cash-flow measurement, facility-level prepayment assumptions, multiple modelled cash-flow paths, credit-adjusted effective interest, full Stage 3 cash shortfalls, complete modification accounting or an approved SICR framework. The staging rules are configurable illustrations only.

Macro conditioning is a direct probit/HPI/unemployment demonstration. The assumptions are not calibrated to a real economy and are not forecast-credible.

### Basel simplifications

The implementation omits jurisdictional rules, maturity adjustments, exposure-class-specific asset correlations, defaulted-exposure treatment, recognition of eligible collateral and guarantees, minimum data and model-use requirements, supervisory floor details and jurisdictional output floor implementations.

The downturn LGD used is a base illustrative value with a floor, not a validated downturn LGD model.

### Monitoring limitations

The binomial grade test uses average grade PD and should not be interpreted as a precise heterogeneous-loan backtest. Prefer a Poisson-binomial test or a portfolio backtesting framework with approved methodology in a production environment.

AUC and Gini are not calibration tests. PSI and KS identify distribution differences but do not establish causality or model failure. Threshold actions must be supplemented by materiality and expert analysis.

### Engineering considerations

The project has no database, authentication, secrets manager, API gateway, model registry, audit history, data lineage, reproducible container or independent monitoring controls. It is not designed for personally identifiable or confidential information.

## Production improvement roadmap

### Data and feature engineering

- Establish a governed data contract and schema validation.
- Add lineage, row-level audit keys and source timestamps.
- Add missing-data, duplicate and referential-integrity checks.
- Use out-of-time and out-of-sample datasets.
- Separate origination, snapshot and default observations.

### IFRS 9 improvements

- Implement contractually accurate cash-flow shortfalls.
- Separate EAD, prepayment, CCF and LGD cash-flow models.
- Build a quantitative SICR framework with expert overrides and reason codes.
- Calibrate macroeconomic pathways and model conditional correlations.
- Produce scenario and instrument-level probability-weighted accounting explanations.
- Support Stage 3 cure, foreclosure, recovery timing and discounting.
- Add independent model outputs and audit-ready reconciliation.

### Regulatory capital improvements

- Implement approved jurisdictional and exposure-class rules.
- Add PD, LGD and EAD model eligibility controls.
- Implement maturity adjustments and supervisory floors where applicable.
- Support collateral, guarantees, netting, non-defaulted and defaulted exposures.
- Separate expected and unexpected loss and reconcile RWA to portfolio changes.

### Monitoring and validation improvements

- Implement Poisson-binomial and score-binned calibration tests.
- Use calibration curves, deciles and confidence intervals.
- Apply rolling PSI, KS, AUC, Brier and Gini windows.
- Add challenger models and out-of-time validation.
- Separate population drift, concept drift and outcome drift.
- Define red/amber escalation rules and governance owners.

### Engineering improvements

- Replace loose configuration with a schema-validated configuration model.
- Add exact dependency locking and CI test matrix.
- Build Docker or Dev Container setup.
- Add structured logging and run identifiers.
- Publish a versioned model card and data card.
- Add API endpoints or batch orchestration if required.
- Add access control before handling real information.

## Interview discussion points

- Why accounting ECL and regulatory capital serve different purposes.
- Why PIT PD is macro-sensitive while TTC PD is intended to be more cycle-neutral.
- How marginal PD differs from cumulative and conditional PD.
- Why Stage 2 lifetime ECL can increase sharply despite no formal default.
- How scenario weights affect ECL and how invalid weights should fail.
- Why Stage 3 requires cash-flow detail and should not be described as a simple PD × LGD calculation.
- How PSI identifies distribution shift but AUC identifies ranking performance.
- Why Brier and observed-to-expected analysis are central to calibration.
- Why grade-level binomial tests are approximations for heterogeneous exposures.
- Which controls are needed before real financial or regulatory use.

## Repositories and public usage

The project should be shared only as a synthetic educational implementation. Do not add real loan data, personal information, proprietary assumptions or regulator-specific interpretations to public repositories. Keep `config.yaml` assumptions clearly illustrative and document every change to formulas or thresholds.
