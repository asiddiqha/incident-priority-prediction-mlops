# Incident Priority Prediction: End-to-End Data Science and MLOps

[![ci](https://github.com/asiddiqha/incident-priority-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/asiddiqha/incident-priority-prediction-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.1-0194E2)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

Flags IT service tickets that are likely to become **Priority 1 or 2 at the moment they are opened**, so the service desk can act before an incident escalates, and forecasts **weekly ticket volume** for staffing.

The project walks through the full data science workflow, step by step: data quality and leakage audit, statistical testing, anomaly detection, feature engineering and selection, hyperparameter tuning, imbalance-aware evaluation with confidence intervals, time-series forecasting, and production MLOps (MLflow registry, FastAPI, Streamlit, Docker, GitHub Actions, drift monitoring and retraining).

📄 **Full project report (12 pages, PDF):** [Incident_Priority_Prediction_Report.pdf](Incident_Priority_Prediction_Report.pdf)

## The problem it solves in production

- **Problem:** urgent (P1/P2) incidents are only about 1.5% of tickets and are usually recognised after manual triage sets Impact and Urgency. By then the outage may already be affecting users, and agents cannot hand-check every new ticket.
- **Objective:** score every ticket *at the moment it is logged*, using only information available then, and route the likely-urgent ones to immediate review with a plain-language reason; forecast weekly volume so the desk can plan staffing.
- **Outcome on held-out data:** catches 82 of every 100 urgent tickets while sending 9 of every 100 tickets for review, about 38% fewer reviews than the internship model at the same catch rate. The service monitors incoming tickets and retrains when patterns shift.

It extends a project I worked on during my AI/ML internship at Rubixe (ABC Tech ITSM data, 46,606 tickets), shared here with permission.

![Streamlit UI](screenshots/streamlit_triage_high_risk.png)

## Results

| Stage | Outcome |
|---|---|
| Data | 46,606 tickets; 1,380 never-triaged tickets removed for classification; **1.55% positive** (700 P1/P2); stratified 60/20/20 split |
| Leakage audit | Impact × Urgency maps to exactly one Priority for 100% of combinations, so both are excluded; only intake-time fields are used |
| Feature engineering | 6 raw fields → 92 features (calendar, cyclical, CI hierarchy, frequency and out-of-fold target encoding, recent-load counts); 5-fold CV PR-AUC **0.391 → 0.421** with the same model |
| Tuning | Optuna TPE with stratified CV on train only, 45 trials logged to MLflow; LightGBM CV PR-AUC 0.42 → **0.47** |
| Model selection (validation PR-AUC) | 8 candidates; **tuned XGBoost 0.374** selected (tuned LightGBM 0.371, internship baseline 0.318) |
| Decision threshold | chosen on validation: highest precision with recall ≥ 80% |
| Held-out test (used once) | PR-AUC **0.547** (95% CI 0.47 to 0.63), recall **82.1%** (95% CI 76% to 88%), flags **8.6%** of tickets |
| vs internship baseline at the same recall policy | flags 8.6% vs 14.0% of tickets: **~38% fewer reviews** for the same coverage (McNemar p ≈ 1e-50) |
| Temporal check (train older → test newest 20%) | PR-AUC 0.33, recall 72%: performance drops on newer tickets, which motivates monitoring |
| Forecasting | SARIMAX + Fourier seasonality + holiday dummy: backtest MAE **140 tickets/week (8.8% MAPE)**, residuals pass Ljung-Box |
| Monitoring | stable batch: prediction PSI 0.05, no action; injected outage batch: PSI 0.32, 9/17 features drifted, so retraining was triggered, version 2 registered and promoted |
| CI | pytest (10 tests incl. leakage checks) → Docker build → container smoke test, on every push |

An honest note on the numbers: with only 140 positives per split, PR-AUC moves by roughly ±0.08 between splits (validation 0.37, test 0.55). That is why the test metrics come with bootstrap intervals and why no claim rests on small differences.

## The step-by-step workflow (notebooks)

| # | Notebook | Highlights |
|---|---|---|
| 00 | `00_Internship_Original_Notebook` | the original internship analysis this project builds on |
| 01 | `01_Data_Understanding_and_Quality` | schema, non-standard missing markers, rare-event target with a Wilson CI, leakage audit, system go-live artefact |
| 02 | `02_Statistical_Analysis` | descriptives, normality tests (Shapiro, D'Agostino, Anderson-Darling, Q-Q), Fisher exact + odds ratios + Cohen's h, chi-square + bias-corrected Cramér's V + Benjamini-Hochberg, Mann-Whitney + rank-biserial, Welch t + Cohen's d, KS, point-biserial, Levene, ANOVA + η², Kruskal-Wallis + ε², Tukey HSD, Pearson vs Spearman |
| 03 | `03_Anomaly_Detection` | z-score, modified z (MAD), IQR, Isolation Forest, LOF, Jaccard agreement, weekday-adjusted daily anomalies |
| 04 | `04_Feature_Engineering_and_Selection` | 7 feature families as sklearn transformers; filter (chi², ANOVA F, mutual information), wrapper (RFECV), embedded (Lasso, tree gain), permutation importance, PCA, consensus ranking, ablation |
| 05 | `05_Model_Development_Tuning_and_Evaluation` | Optuna search, 8-model comparison, threshold policy, calibration, bootstrap CIs, McNemar, temporal robustness, MLflow registry |
| 06 | `06_Time_Series_Forecasting` | STL, ADF + KPSS, ACF/PACF, 8 models in a rolling-origin backtest, Ljung-Box, interval forecast |
| 07 | `07_Deployment_Monitoring_and_Retraining` | API with per-prediction explanations, PSI/KS/chi-square drift, auditable retraining, CI/CD |

Key findings along the way:
- Weekend tickets are P1/P2 **10.6%** of the time vs 1.5% on weekdays (odds ratio 7.9); off-hours tickets about 3×.
- The signal is mostly *which CI / WBS* is affected, so encoding strategy mattered more than model choice.
- PCA **hurt** (CV PR-AUC 0.43 → 0.40): it keeps high-variance directions, while the rare-class signal sits in low-variance ones.
- Feature selection was tested, not assumed: the top-10 consensus subset won with default parameters but lost after tuning, so all features were kept.
- Isolation Forest outliers (on post-resolution fields) are 5.6× more often P1/P2; LOF outliers show no link. That is an operational insight, not a model feature (it would leak).

## How it works

```
itsm_incidents.csv ─► validate + clean ─► stratified 60/20/20 split
                                              │
        sklearn Pipeline: intake-time feature transformers ─► model
              │  Optuna tuning (CV on train) ─► 8 candidates ─► MLflow tracking
              ▼
     validation: select by PR-AUC, set threshold ─► test once (bootstrap CIs, McNemar)
              ▼
     MLflow Registry ── promotion gate ──► @production ─► artifacts/best_model.pkl
              ▼
     FastAPI (/predict, /predict/batch, /forecast, /model-info) ─► Docker ─► GitHub Actions
              │                                          ▲
     Streamlit UI                 drift (PSI, KS, chi², Evidently) ─► retraining decision ─► retrain
```

## Screenshots

| MLflow experiment runs | MLflow Model Registry (`@production`) |
|---|---|
| ![runs](screenshots/mlflow_runs.png) | ![registry](screenshots/mlflow_registry.png) |

| Streamlit: weekly volume forecast | Streamlit: model and monitoring |
|---|---|
| ![forecast](screenshots/streamlit_forecast.png) | ![monitoring](screenshots/streamlit_model_monitoring.png) |

| Streamlit: routine ticket with plain-language reasons | MLflow: forecasting experiment |
|---|---|
| ![routine](screenshots/streamlit_low_risk_result.png) | ![forecast runs](screenshots/mlflow_forecast_runs.png) |

### FastAPI (Swagger UI at `/docs`)

| Endpoints | Live `/predict` call: request and response |
|---|---|
| ![swagger endpoints](screenshots/swagger_endpoints.png) | ![swagger predict](screenshots/swagger_predict.png) |

### GitHub Actions CI

Every push runs the tests, then builds the Docker image and checks that `/health`, `/predict` and `/forecast` answer inside the container.

![GitHub Actions CI](screenshots/github_actions_ci.png)

## Synthetic data

The real data has only 26 stable weeks (Oct 2013 to Mar 2014), too short for seasonal forecasting or a realistic drift simulation. `src/synthetic.py` generates a two-year continuation (`data/synthetic/`): daily volume follows the real weekday profile, recent level and negative-binomial noise, plus yearly seasonality, holidays, mild growth and rare outage spikes; each synthetic ticket copies the attributes of a randomly drawn real ticket, with new configuration items appearing over time. It is used for the forecasting backtest and the monitoring batches. **The classifier is trained and tested on real tickets only.**

## Repository layout

```
├── notebooks/                    # 00-07: the step-by-step workflow, executed with outputs
├── src/
│   ├── data_prep.py              # validation, cleaning, splits, preprocessing pipelines
│   ├── features.py               # feature-engineering transformers (time, frequency, target enc., recent load)
│   ├── stats_analysis.py         # tests, effect sizes, intervals, bootstrap, McNemar
│   ├── anomaly.py                # z-score, MAD, IQR, Isolation Forest, LOF, daily anomalies
│   ├── feature_selection.py      # filter / wrapper / embedded / permutation / PCA / ablation
│   ├── tune.py                   # Optuna + MLflow nested runs
│   ├── train.py                  # candidates, threshold, test, registry + promotion gate
│   ├── evaluate.py               # imbalance-aware metrics, threshold policy
│   ├── forecast.py               # diagnostics, 8 models, rolling backtest, MLflow
│   ├── synthetic.py              # synthetic continuation
│   ├── generate_current_batch.py # stable and shifted production batches
│   ├── monitoring.py             # PSI, KS, chi-square, Evidently report
│   └── retrain.py                # multi-signal retraining decision
├── app.py                        # FastAPI service
├── streamlit_app.py              # UI that calls the API
├── tests/test_app.py             # API contract, leakage and stats tests
├── artifacts/                    # model, metrics, forecasts, drift outputs
├── mlflow.db, mlruns/            # MLflow tracking store and registry
├── Dockerfile, requirements*.txt
└── .github/workflows/            # ci.yml, monitoring.yml, retrain.yml
```

## Run it

Python 3.13. On macOS install the OpenMP runtime first: `brew install libomp`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Full pipeline**

```bash
python -m src.synthetic                 # synthetic continuation (already committed)
python -m src.tune                      # Optuna tuning (LGBM_TRIALS / XGB_TRIALS env vars)
python -m src.feature_selection         # selection study + ablation
python -m src.train                     # candidates, threshold, test, registry
python -m src.forecast                  # forecasting backtest + forecast
python -m src.generate_current_batch && python -m src.monitoring && python -m src.retrain
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://localhost:5000
```

**API and UI**

```bash
uvicorn app:app --port 8000             # docs at http://localhost:8000/docs
streamlit run streamlit_app.py          # http://localhost:8501
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"CI_Name":"SUB000456","CI_Cat":"application","CI_Subcat":"Server Based Application","WBS":"WBS000073","Category":"incident","Open_Time":"20-03-2014 09:15"}'
```

**Docker**

```bash
docker build -t incident-priority-api .
docker run -d -p 8000:8000 incident-priority-api
```

**Tests**: `pytest -q`

## Limitations and next steps

- Performance drops on the newest tickets (temporal PR-AUC 0.33): retrain regularly and monitor; retrain on newly triaged labels when available.
- The recent-load features use a ticket-history snapshot; in production they would read live from the ITSM database.
- Scores are used for ranking with a threshold; add isotonic calibration if literal probabilities are needed.
- Forecasting results on the extended series reflect the synthetic continuation; re-run the backtest when more real history is available.
