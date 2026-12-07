# RetainIQ: HR Retention Console

**An HR web app that predicts which employees may leave, explains why, and plans retention budgets that stay safe even when the model is wrong.**
It reproduces a published attrition study without data leakage and adds one novelty: the **Rashomon-Robust Retention Planner**.
Stack: scikit-learn pipeline → Flask REST API → Angular 21 HR app → GitHub Actions CI → GitHub Pages (predictions run in the browser).

[![CI](https://github.com/231998-Laiba/employee_attrition_prediction_performance/actions/workflows/ci.yml/badge.svg)](https://github.com/231998-Laiba/employee_attrition_prediction_performance/actions/workflows/ci.yml)
[![Pages](https://github.com/231998-Laiba/employee_attrition_prediction_performance/actions/workflows/pages.yml/badge.svg)](https://github.com/231998-Laiba/employee_attrition_prediction_performance/actions/workflows/pages.yml)

| | |
|---|---|
| **Live site (GitHub Pages)** | https://231998-laiba.github.io/employee_attrition_prediction_performance/ |
| **Repository** | https://github.com/231998-Laiba/employee_attrition_prediction_performance |
| **Reproduced paper** | Pratama, Fatchan & Hadikristanto (2024). *Improving Employee Retention Through Prediction and Risk Management Using Machine Learning.* IJARSS 2(6), 475–484. [doi:10.59890/ijarss.v2i6.1960](https://doi.org/10.59890/ijarss.v2i6.1960) |
| **Task** | Binary classification: will an employee leave (`Attrition` = Yes/No)? |
| **Data** | IBM HR Analytics Employee Attrition & Performance: all 1,470 employees (237 leavers, 16.1%), **all 35 columns** (34 inputs + `Attrition`) + 7 paper-engineered features |
| **Novelty** | **Rashomon-Robust Retention Planner:** advice and budget plans tested on 200 equally plausible models and optimised for the worst 5% of outcomes (CVaR). Details in section 2. |
| **Champion** | L1-regularised Logistic Regression in one fitted sklearn `Pipeline` (model v2.0.0) |
| **Headline (honest)** | Test accuracy **88.8%** (95% CI 85.0–92.2%), nested-CV accuracy **88.4% ± 1.3%**, test ROC-AUC **0.822**, nested-CV ROC-AUC **0.834** |

> **Deployment boundary (lab manual Stage 14).** GitHub Pages serves static files only and never runs Python. The live site predicts with a JSON export of the fitted pipeline that runs in the browser. Automated parity tests show it matches the Python pipeline to within 1e-9. Locally, the same UI calls the Flask API through the Angular dev proxy. The badge in the top bar shows which engine is active.

---

## 0. The website (built for HR teams)
| Page | What an HR user does there |
|---|---|
| **Dashboard** | Workforce KPIs (high/medium risk, expected turnover cost), a "talk to these people first" list, risk by department, attrition drivers and hotspots |
| **Employee risk check** | Enter or search an employee (all 35 columns), get the risk, the reasons, and actions marked **Robust** or **Fragile** across 200 models; *Apply* re-scores live |
| **Team risk scan** | Drag in a CSV of the team (same columns as the IBM file; processed in the browser, never uploaded), filter and sort, export scores |
| **Retention planner** ★ | Set a budget, the cost of losing someone and action costs; compare the robust plan with a single-model plan, see the stress test across 200 models, export the plan |
| **Model & research** | Results vs the paper, leakage audit, novelty vs prior work, cost and risk analysis, method and model card |

The sidebar badge shows the engine: **Live API** (Flask, locally) or **In-browser AI** (GitHub Pages). Light and dark themes, responsive down to phone width.

## 1. Research results

### 1.1 Reproducing the paper: method
`ml/train.py` implements the paper's pipeline exactly:
- **Feature merging:** `Education_EducationField`.
- **Six engineered features:** `Avg_Age_in_Department`, `Age_Category`, `Tenure_Ratio`, `Experience_Per_Year`, `Salary_Category`, `HourlyRate_Efficiency`.
- **Cleaning:** the pipeline accepts **all 34 input columns** and a fitted `PaperColumnCleaner` step drops the constant columns (`EmployeeCount`, `Over18`, `StandardHours`) and the `EmployeeNumber` ID; median imputation.
- **Encoding and scaling:** one-hot encoding of the categorical columns; `StandardScaler`.
- **Split and models:** 80/20 `train_test_split`; Logistic Regression (`max_iter=1000`) and a default Random Forest.
- **Evaluation:** overall and per department, in the paper's Table 1 layout.

The feature engineering is a fitted transformer (`backend/attrition_features.py`). Department mean ages and salary tertiles are learned from the training rows only.

### 1.2 Reproducing the paper: per-department accuracy

| Per-department accuracy | HR | R&D | Sales | Mean |
|---|---|---|---|---|
| Paper, Random Forest (reported) | 0.994 | 0.979 | 0.983 | **0.977** |
| Our **correct** reproduction, RF | 0.867 | 0.843 | 0.817 | **0.842** |
| Our **leaky** reproduction, RF (oversample before split) | 0.966 | 0.955 | 0.948 | **0.956** |
| Paper, Logistic Regression (reported) | 0.971 | 0.946 | 0.967 | 0.946 |
| Our correct reproduction, LR | 0.867 | 0.868 | 0.854 | 0.863 |

**Finding: leakage audit.** The paper's near-perfect Random Forest scores (accuracy 0.98–0.99, AUC up to 0.997) appear **only** when leavers are oversampled *before* the split. That leakage gives RF an AUC of 0.997. In that protocol, 49% of "test" rows and 98% of test leavers are exact copies of training rows, so the forest is graded on employees it memorised.

**Closest match to the paper (protocol search).** The paper reports one model per department. Repeating the leaky protocol *per department* brings the Random Forest to **0.978 department-mean accuracy (paper: 0.977)**: HR 1.000, R&D 0.970, Sales 0.965 (paper: 0.994 / 0.979 / 0.983). Its mean absolute gap to all of Table 1 is 0.094, versus 0.403 for correct evaluation. So the paper's headline RF number is reproduced, but only under leakage; exact cell-by-cell equality is impossible because the paper publishes no seed or split. We deploy the honest model.

The leaky protocol does **not** reproduce the paper's LR figures (leaky LR gets about 0.81, because a linear model cannot memorise duplicates). Those figures remain unexplained.

The paper's discussion also reports LR "precision 0.89, recall 0.67, F1 0.42". These are mutually inconsistent: that precision and recall imply F1 ≈ 0.76. Chart: `docs/charts/8_paper_vs_reproduction.png`.

### 1.3 Optimised, leakage-free models
How they were trained and selected:
- **Preprocessing:** same as the paper.
- **Tuning:** `GridSearchCV` with 5-fold stratified CV (ROC-AUC) on the 1,176 training rows only.
- **Champion selection:** the one-standard-error rule. Among models within one SE of the best CV AUC, the simplest wins. The test set never influences any choice.

| Held-out test set (294 rows) | **Logistic Regression** ★ | Random Forest | Gradient Boosting | Stacking (nested ensemble) |
|---|---|---|---|---|
| CV ROC-AUC (train) | 0.844 ± 0.026 | 0.813 | 0.818 | 0.846 |
| CV accuracy | 0.884 | 0.862 | 0.876 | 0.884 |
| **Test accuracy** | **0.888** | 0.823 | 0.857 | 0.888 |
| Test ROC-AUC | 0.822 | 0.780 | 0.801 | 0.822 |
| PR-AUC | 0.624 | 0.413 | 0.533 | 0.616 |
| Weighted F1 | 0.870 | 0.779 | 0.825 | 0.870 |
| Precision / recall (leavers @0.5) | 0.818 / 0.383 | 0.308 / 0.085 | 0.667 / 0.213 | 0.818 / 0.383 |
| Specificity | 0.984 | 0.964 | 0.980 | 0.984 |
| MCC | 0.511 | 0.087 | 0.321 | 0.511 |
| Train − test accuracy | **+0.009** | +0.071 | +0.071 | +0.035 |

Validity checks:
- **Nested CV (5×2 outer):** accuracy 0.884 ± 0.013, ROC-AUC 0.834 ± 0.030.
- **Bootstrap 95% CI on the test set:** accuracy 0.850–0.922, ROC-AUC 0.742–0.894.
- **Majority-class baseline:** 0.840 accuracy.
- **Old 500-row protocol:** 0.920 test accuracy, but its CV AUC is only 0.799 and the test set has just 100 rows, so that result is noise. The project now uses the full dataset, as the paper does.

### 1.4 Performance target (>90%, never below 75%): honest assessment

| Metric (champion) | Value | vs 75% floor | vs 90% target |
|---|---|---|---|
| Test accuracy | 88.8% | ✅ | ✗ (CI upper bound 92.2%) |
| Nested-CV accuracy | 88.4% | ✅ | ✗ |
| Specificity | 98.4% | ✅ | ✅ |
| Weighted F1 | 87.0% | ✅ | ✗ |
| ROC-AUC (test / nested) | 82.2% / 83.4% | ✅ | ✗ |
| Recall / F1 on leavers @0.5 | 38.3% / 52.2% | ✗ | ✗ |

**Why 90% is not reached without cheating:**
- Only 16% of employees leave. Predicting "stays" for everyone already scores 84%.
- A strongly tuned linear model, three non-linear models and a stacking ensemble all plateau at about 0.83–0.85 AUC under correct validation. That is the information ceiling of these 30 attributes.
- Every route to >95% that we found (oversampling before the split, evaluating on training rows, selecting on the test set) is data leakage, so we report the leakage instead of the inflated number.
- Minority-class recall is a threshold choice. The cost-sensitive threshold below raises recall to 81% at the expense of accuracy.

## 2. Novelty: Rashomon-Robust Retention Planner
**Problem.** Retention advice, and every budget optimiser we found, trusts **one** fitted model. Many other models fit the same data almost equally well (the *Rashomon effect*), and they disagree about which actions help whom. A plan built on one model can promise savings that vanish under an equally good model.

**Method** (`backend/robust_planner.py`, mirrored in `frontend/src/app/engine/robust-planner.ts`):
1. **200 plausible models.** The champion is refitted on 200 bootstrap resamples of the training split, sharing its fitted preprocessing. Test ROC-AUC ranges from 0.756 to 0.853 (champion 0.822): all are credible.
2. **Robust action scoring.** For every employee × HR action (end overtime, cut travel, stock options, 5% raise, training, flexible schedule, role enrichment, team climate), it computes the risk reduction under all 200 models. It reports **model agreement** (the share of models where risk drops) and the 5th–95th percentile band. The models disagree on **18% of the 1,636 employee–action pairs**.
3. **Risk-averse budget plan.** It chooses at most one action per employee to maximise the plan's **CVaR-5%**: the average saving across the worst 5% of models. The solver is an iterated worst-case knapsack: an exact multiple-choice knapsack DP in $250 steps, with scenario weights that move toward the current worst models. Only actions with ≥90% agreement are eligible. Spending nothing (CVaR $0) is the baseline a plan must beat.
4. **Stress test.** The robust plan and a single-model plan (a knapsack on the champion's point estimates) are both re-scored under all 200 models.

**Results** (held-out workforce of 294, $15k replacement cost, default action costs):

| Budget | Single-model plan: worst 5% | its chance of loss | **Robust plan: worst 5%** | its chance of loss |
|---|---|---|---|---|
| $10k | −$1.5k | 6.0% | **$0.9k** | **0%** |
| $20k | −$2.0k | 4.5% | **$2.9k** | **0%** |
| $30k | $1.2k | 1.0% | **$4.0k** | **0%** |
| $60k | $4.3k | 0.5% | **$5.6k** | **0%** |
| $100k | $1.7k | 2.0% | **$5.6k** (spends only $67.5k) | **0%** |
| $150k | −$0.8k | 2.5% | **$5.6k** (spends only $67.5k) | **0%** |

The robust plan never lost money in any of the 200 models at any budget, and it stops spending once extra actions only add risk. Backtest at $60k: 16 of the 27 employees it targets actually left (59%, vs a 16% base rate).

**Is it new?** Closest prior work and the difference:

| Prior work | What it does | What it lacks |
|---|---|---|
| Pratama et al. 2024 (base paper) | LR/RF prediction by department | No interventions, budget or model uncertainty |
| Counterfactual–Dialectical Optimization, MDPI *Information* 16(12):1053 (2025) | Prediction + causal effects + budget-constrained retention allocation | Its published abstract describes no optimisation over a set of plausible predictive models and no CVaR objective |
| Employee Impact Budget Optimizer (GitHub, OctavioPB) | ILP retention budget, Monte Carlo forecast bands, synthetic data | Single fitted classifier; uncertainty on forecasts only |
| ROAR, BetaRCE (arXiv 2408.04842), ElliCE (arXiv 2602.07674) | Counterfactual explanations robust to model change | One individual at a time; no HR budget or portfolio |
| Predictive churn and the Rashomon set (arXiv 2402.07745) | Measures disagreement among near-optimal models | Analysis only; no decisions |
| Visier, Workday (commercial) | Flight-risk scores and dashboards | No published model-multiplicity-robust budget planning |

In our literature and GitHub search we found no attrition work that combines (1) action scoring across an ensemble of plausible models, (2) per-recommendation model agreement, and (3) budget optimisation of the worst-case (CVaR) total saving. This means "not found in the prior work we searched", not a guarantee.

**Supporting analyses (not claimed as novel, because similar work exists):** cost-sensitive decision threshold (threshold 0.10: $270k vs $441k at 0.50 vs $705k with no action), leakage audit of the paper, department risk portfolio, and the parity-tested in-browser engine.

## 3. Architecture

```mermaid
flowchart LR
  A[Angular SPA<br/>localhost:4200] -- /api/* --> B[Angular dev proxy]
  B --> C[Flask API 127.0.0.1:5000<br/>validation]
  C --> D[sklearn Pipeline<br/>clean → engineer → impute/scale/one-hot → LR]
  D --> E[probability · risk band · drivers<br/>robust actions · cost decision]
  C --> R[Robust planner<br/>200 plausible models · CVaR knapsack]
  R --> A
  E --> A
  F[ml/train.py] --> G[model_bundle.joblib]
  F --> H[model-report.json · charts]
  F --> I[model-browser.json<br/>+ parity fixtures]
  I --> J[GitHub Pages SPA<br/>in-browser inference]
  K[git push] --> L[Actions CI: pytest · retrain · pytest · vitest · ng build]
  K --> M[Pages workflow: ng build → deploy]
```

**Single source of truth.** `ml/train.py` writes all of these together, so they cannot drift apart:
- the Flask bundle;
- the API schema;
- the Angular `feature-schema.ts`;
- the model report used by the dashboards;
- the browser model and its parity fixtures.

## 4. Project structure
```
backend/   app.py (Flask)  robust_planner.py (NOVELTY)  attrition_features.py (cleaner + paper features)
           recommendations.py  cost_analysis.py  make_payload.py  test_pipeline.py  test_api.py  requirements.txt
           models/model_bundle.joblib (pipeline + 200 plausible models + demo workforce)
           tests/ (52 pytest tests incl. parity and planner fixtures)
ml/train.py   replication · leakage audit · tuning · nested CV · cost threshold · exports · charts
data/      IBM HR CSV + one non-sensitive sample record
frontend/  Angular 21 standalone app
           src/app/pages/    dashboard · employee · team · planner · insights (hash routes)
           src/app/engine/   browser-model.ts  robust-planner.ts (+ 15 vitest tests incl. Python plan parity)
           src/app/sections/ research · novelty (supporting analyses)   src/app/ui/ SVG charts, directives
           public/model-report.json  public/model-browser.json   proxy.conf.json
docs/      TECHNICAL_REPORT.md  model_report.json  charts/ (9 figures)  environment.txt
.github/workflows/  ci.yml  pages.yml  docker-build.yml        Dockerfile  render.yaml  run_local.ps1
compose.yaml  backend/Dockerfile  frontend/Dockerfile  (Docker Compose stack, see DOCKER_GUIDE.md)
```

## 5a. Run with Docker (Lab 13)
Both parts run as containers: `retainiq-backend` (Flask API + model, port 5000) and `retainiq-frontend` (Angular, port 4200).

```powershell
docker compose up --build -d   # build both images and start both containers
docker compose ps              # both should be "Up"
docker compose down            # stop and remove the containers
```
Then open http://localhost:4200 (website) and http://localhost:5000/health (API). Full beginner walkthrough: [DOCKER_GUIDE.md](DOCKER_GUIDE.md). CI: `.github/workflows/docker-build.yml` builds both images and checks `/health` on every push.

## 5. Run locally (Windows PowerShell)
Prerequisites: Python 3.12+ (developed on 3.14, CI uses 3.12), Node.js 20.19+ or 22 LTS, Git. Recorded versions: `docs/environment.txt`.

```powershell
# 1. Backend environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt

# 2. (Optional) retrain: replication, leakage audit, protocol search, tuning, nested CV, 200 plausible models, exports (about 5 min)
python ml\train.py

# 3. Verify the model and run the tests
python backend\make_payload.py
python backend\test_pipeline.py              # PASS: local inference
python -m pytest -q backend\tests            # 52 passed

# 4. Terminal 1 - Flask (keep open)
python backend\app.py                        # http://127.0.0.1:5000/health

# 5. Terminal 2 - Angular with proxy (keep open)
cd frontend
npm ci
npm start                                    # http://localhost:4200
npx ng test --watch=false                    # 15 passed (engine + planner parity)

# 6. Terminal 3 - checks through the proxy
curl.exe --noproxy "*" -i http://localhost:4200/api/health
python backend\test_api.py
```
Shortcut: `.\run_local.ps1`. If Flask is not running, the UI falls back to the in-browser engine automatically, and you can switch engines with the badge in the top bar.

## 6. API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness, model name/version, feature count |
| GET | `/schema` | Names, types, ranges and allowed categories of all 34 inputs (constant/ID columns have defaults) |
| GET | `/report` | Full research report (replication, leakage audit, models, CV, costs) |
| GET/POST | `/cost-analysis` | Optional `replacement_cost`, `intervention_cost`; returns optimal threshold, savings, cost curve |
| POST | `/predict` | Employee record (34 inputs; the 4 constant/ID columns may be omitted). Returns `prediction`, `probability_leave`, `risk_level`, `action_recommended`, `drivers`, and robust `recommendations` (`robustness`, `reduction_low/high`, `verdict`, `cost`) |
| GET | `/actions` | HR intervention catalogue with default costs |
| POST | `/plan` | **Novelty.** Optional `budget`, `replacement_cost`, `min_robustness`, `action_costs`, `employees` (defaults to the demo workforce). Returns the robust and single-model plans with stress tests |

Validation rejects missing or extra fields, wrong types, out-of-range numbers and unknown categories with clear 400 errors. Risk bands: Low < 0.35 ≤ Medium < 0.60 ≤ High.

## 7. Testing and CI/CD
- **pytest (52):**
  - API positive and negative cases, including `/plan` and `/actions` validation;
  - planner: exact knapsack vs brute force, budget and one-action-per-employee rules, robust plan beats the single-model plan's CVaR, never worse than doing nothing, protected attributes never touched;
  - all 35 columns accepted, constant/ID columns removed by the pipeline;
  - cost analysis, recommendations, paper feature formulas and leakage safety, report integrity;
  - **Python ↔ browser parity** for probabilities and for whole retention plans.
- **vitest (15):** the TypeScript engine reproduces sklearn probabilities to within 1e-6 and the Python planner's plans exactly, plus features, validation and cost logic.
- **`ci.yml`:** pytest → retrain from scratch → pytest on the fresh bundle → vitest → production `ng build`, with artifacts uploaded.
- **`pages.yml`:** production build with `--base-href /<repo>/`, then deploy to GitHub Pages. One-time setup: Settings → Pages → Source: GitHub Actions.
- **Optional public API:** `render.yaml` + `Dockerfile` (gunicorn). The repository owner must connect it on Render; the Pages site does not need it.

## 8. Limitations and ethics
- One public dataset, and its realism is uncertain. With 237 leavers, minority-class precision is limited.
- The model finds correlations, not causes. Actions and plans are model what-ifs, not guaranteed effects; the robust planner guards against model uncertainty, not against confounding.
- Protected attributes (age, gender, marital status) are model inputs. A fairness audit is needed before any real use, and these attributes are never suggested for change.
- Decision support only: never use it as the sole basis for HR decisions, and discuss support with the employee.

Full write-up: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).
