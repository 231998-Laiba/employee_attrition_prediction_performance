# Technical Report — Reproducing and Extending an Employee-Attrition Study as a Deployed Full-Stack Application

Student 231998 · Model v2.0.0 · All numbers are produced by `python ml/train.py` (seed 42) and stored in `docs/model_report.json`.

## 1. Objective
1. Reproduce the method and results of Pratama, Fatchan & Hadikristanto (2024), *Improving Employee Retention Through Prediction and Risk Management Using Machine Learning*, IJARSS 2(6):475–484.
2. Build the best model achievable **without data leakage** and report its performance honestly against the target of >90% (floor 75%).
3. Add one novelty not found in prior work: the **Rashomon-Robust Retention Planner** (§3.5, §4.7, §4.8).
4. Deliver it as a tested, deployed system following the 15-stage *ML Full-Stack CI/CD Lab Manual*: fitted bundle → Flask API → Angular form → Git/GitHub → Actions CI → GitHub Pages.

## 2. Data
IBM HR Analytics Employee Attrition & Performance:
- 1,470 employees and 35 columns; the target `Attrition` is Yes for 237 employees (16.1%).
- **All 35 columns are used by the system.** The model and the HR form accept all 34 input columns (35 minus the target). A fitted `PaperColumnCleaner` step inside the pipeline removes the columns that are constant in the training data (`EmployeeCount`, `Over18`, `StandardHours`, as the paper does) and the `EmployeeNumber` ID. The ID is kept for HR records and plan exports.
- 30 informative inputs remain after cleaning: 23 numeric and 7 categorical. There are no missing values, but imputers are kept, as in the paper, for robustness.
- **Change from v1:** the previous version used a 500-row sample. It now uses the full dataset, like the paper. With the sample, the test set had only 100 rows and test scores were noisy: 0.92 test accuracy against a CV AUC of 0.80.

## 3. Method

### 3.1 Paper preprocessing (implemented exactly)

| Step | Paper | Implementation |
|---|---|---|
| Feature merging | `Education_EducationField` | `"{Education}_{EducationField}"` |
| New features | `Avg_Age_in_Department`, `Age_Category`, `Tenure_Ratio` | dept mean age (learned on train); Young < 30 ≤ Middle-aged < 45 ≤ Old; YearsAtCompany / TotalWorkingYears (0 if no experience) |
| Feature engineering | `Experience_Per_year`, `Salary_Category`, `HourlyRate_Efficiency` | TotalWorkingYears / Age; Low/Medium/High by training tertiles of MonthlyIncome; DailyRate / HourlyRate (implied paid hours per day) |
| Cleaning | drop constant columns, median-fill | as paper, plus the ID column; `SimpleImputer(median)` / `most_frequent` |
| Encoding | one-hot | `OneHotEncoder(handle_unknown="ignore")` |
| Normalisation | `StandardScaler` | inside the pipeline |
| Split | 80/20 `train_test_split`, fixed seed | stratified, seed 42 (1,176 / 294) |
| Models | LR `max_iter=1000`, Random Forest | identical for the replication |

The paper does not define the exact bins or formulas. Where it is ambiguous, the choice is documented above and implemented once in `backend/attrition_features.py`.

The engineering step is a scikit-learn transformer (`PaperFeatureEngineer`) placed **inside** the saved pipeline:
- anything learned from data (department means, salary tertiles) is fitted on training rows only;
- the API and browser accept the full 34-column employee record, as lab manual §1.3 requires (the 4 constant/ID columns have defaults and may be omitted).

### 3.2 Leakage audit
We repeat the replication with one change: leavers are randomly oversampled to class balance **before** the 80/20 split. This is a common mistake that the paper's results are consistent with. We then measure how many "test" rows are exact copies of training rows.

**Protocol search (B2).** The paper's Table 1 reports one model per department. We therefore also run the leaky protocol per department (oversample within each department, then split), and score each protocol by its mean absolute gap to all 24 Table 1 numbers (accuracy, AUC, precision and recall for 3 departments × 2 models).

### 3.3 Optimised models
- **Grid search:** `GridSearchCV`, 5-fold stratified CV, ROC-AUC, training split only.
  - Logistic Regression: saga solver; C ∈ {0.03, 0.1, 0.3, 1}; L1 or L2; class weights None or balanced.
  - Random Forest: 300 trees; depth {None, 8}; min leaf {1, 4}; max_features {sqrt, 0.3}; class weights.
  - HistGradientBoosting: learning rate {0.03, 0.1}; depth {2, 3}; iterations {150, 300}; L2 {0, 1}.
- **Stacking ensemble:** the tuned LR, RF and GB as base learners, with a logistic meta-learner and 5-fold internal CV. This is the "nested ensemble" the paper describes.
- **Selection:** the one-standard-error rule on CV ROC-AUC. Among models within one SE of the best, the simplest wins. The test set is never used for any decision.
- **Unbiased estimate:** nested CV (outer 5-fold × 2 repeats, inner 5-fold grid search) over all 1,470 rows, plus a 1,000-resample bootstrap CI on the test set.

### 3.4 Decision layer
- **Cost-sensitive threshold:** chosen to minimise FN × $15,000 + FP × $1,500, using 5-fold out-of-fold predictions on the training split. It is validated afterwards on the test set.
- **Recommendations:** one-feature what-ifs over HR-controllable factors, keeping the best alternative per factor (up to three). They are produced only for Medium and High risk.

### 3.5 Novelty: Rashomon-Robust Retention Planner
**Motivation.** Retention advice, and every budget optimiser we found, is computed from a single fitted model. With 1,176 training rows, many models fit almost equally well and disagree about individual effects (model multiplicity, the "Rashomon effect"). We plan so that decisions hold across that set of models.

1. **Plausible-model set.** B = 200 refits of the champion's classifier (same hyper-parameters) on bootstrap resamples of the training split, sharing the champion's fitted cleaner, feature engineer and encoder. Every model therefore lives in the same feature space and is exported to the browser as a weight matrix.
2. **Action scoring.** Eight HR actions with default costs: end overtime ($4k), cut frequent travel ($1.5k), +1 stock-option level ($2.5k), +5-point raise (5% of annual income), +2 trainings ($1k), +1 work-life balance ($2k), +1 job satisfaction ($1.5k), +1 environment satisfaction ($1k). Protected attributes are never changed. For employee *i* and action *a*, Δ<sub>b</sub>(i,a) = p<sub>b</sub>(x<sub>i</sub>) − p<sub>b</sub>(x<sub>i</sub> after a). We report the champion's Δ, the 5th–95th percentile of Δ<sub>b</sub>, and robustness = share of b with Δ<sub>b</sub> > 0. An action is **robust** if robustness ≥ 0.9 and its 5th-percentile reduction is positive.
3. **Objective.** Pick at most one action per employee, with total cost ≤ budget, to maximise CVaR<sub>5%</sub> of total net saving S<sub>b</sub> = Σ (R·Δ<sub>b</sub> − cost), where R is the replacement cost. Only actions with robustness ≥ 0.9 are eligible, and the empty plan (CVaR 0) is the baseline.
4. **Solver: iterated worst-case knapsack.**
   - Start with uniform scenario weights w.
   - Repeat at most 15 times:
     - solve the exact multiple-choice knapsack (DP over the budget in $250 units) with values R·(Δ·w) − cost;
     - compute S<sub>b</sub> for every model;
     - move w halfway toward the uniform distribution on the 10 worst models.
   - Return the best-CVaR plan found.
   This is a supergradient-style heuristic for the concave CVaR objective. A brute-force test confirms the inner knapsack is exact.
5. **Baseline ("single-model plan").** The same knapsack on the champion's point estimates R·Δ − cost, as point-estimate optimisers do. Both plans are stress-tested on all 200 models.
6. **Parity.** `robust_planner.py` and `robust-planner.ts` produce identical plans on a fixture of 60 employees (pytest and vitest).

## 4. Results

### 4.1 Replication (correct protocol)
| Model | Accuracy | ROC-AUC | Precision | Recall | Dept-mean accuracy |
|---|---|---|---|---|---|
| Logistic Regression (paper config) | 0.864 | 0.824 | 0.640 | 0.340 | 0.863 |
| Random Forest (paper config) | 0.837 | 0.777 | 0.462 | 0.128 | 0.842 |

The paper reports 0.946 (LR) and 0.977 (RF) department-mean accuracy.

Per department, our numbers are noisy because the HR test group has only 15 employees, 2 of whom left. Sales is the most predictable department (LR AUC 0.92).

### 4.2 Leakage audit
| Model (oversampled before split) | Accuracy | ROC-AUC | Precision | Recall | Dept accuracies (HR / R&D / Sales) |
|---|---|---|---|---|---|
| Random Forest | 0.953 | **0.997** | 0.928 | 0.984 | 0.966 / 0.955 / 0.948 |
| Logistic Regression | 0.806 | 0.898 | 0.798 | 0.818 | 0.793 / 0.797 / 0.825 |

In the leaky protocol, 49.2% of test rows and **98.4% of test leavers** also appear in the training set. The Random Forest reproduces the magnitude and pattern of the paper's Table 1 (RF AUC 0.980–0.997, accuracy 0.979–0.994, recall up to 0.996), while correct evaluation gives about 0.84.

We therefore conclude that the paper's RF results are not evidence of generalisation. Its LR results are not reproduced by either protocol.

The paper is also internally inconsistent in other ways:
- its abstract concludes that LR is best, while its conclusion says RF is best;
- its discussion lists precision 0.89, recall 0.67 and F1 0.42, which cannot co-occur.

### 4.3 Optimised models (test n = 294)
| | LR ★ | RF | GB | Stacking |
|---|---|---|---|---|
| CV ROC-AUC | 0.844 ± 0.026 | 0.813 ± 0.038 | 0.818 ± 0.029 | 0.846 ± 0.029 |
| Test accuracy | **0.888** | 0.823 | 0.857 | 0.888 |
| Test ROC-AUC | 0.822 | 0.780 | 0.801 | 0.822 |
| PR-AUC | 0.624 | 0.413 | 0.533 | 0.616 |
| F1 leavers | 0.522 | 0.133 | 0.323 | 0.522 |
| MCC | 0.511 | 0.087 | 0.321 | 0.511 |
| Train − test accuracy | 0.009 | 0.071 | 0.071 | 0.035 |
| Best parameters | C = 0.3, L1, no class weight | depth 8, leaf 4, sqrt | lr 0.1, depth 2, 150 iter | — |

**Champion: Logistic Regression.**
- Stacking had the highest CV AUC (0.846), but LR (0.844) is within one SE (0.013), so the simpler, interpretable and browser-exportable model wins.
- Its LR confusion matrix is [[243, 4], [29, 18]].
- Nested CV gives accuracy **0.884 ± 0.013** and ROC-AUC **0.834 ± 0.030**.
- The test-set 95% bootstrap CI is accuracy 0.850–0.922 and AUC 0.742–0.894.
- It overfits very little (gap +0.009).

**Strongest drivers** (permutation importance on the test set):

| Driver | Share of importance |
|---|---|
| Overtime | 31% |
| Companies worked before | 10% |
| Years since last promotion | 7% |
| Monthly income | 7% |
| Job satisfaction | 6% |
| Business travel | 6% |

### 4.4 Target assessment
- **Accuracy-type metrics clear the 75% floor:** accuracy 88.8%, nested accuracy 88.4%, specificity 98.4%, weighted F1 87.0%, AUC 82–83%. Accuracy approaches but does not reach 90%; the CI upper bound is 92.2%.
- **Minority-class metrics at threshold 0.5 do not:** recall 38%, F1 52%.

**Why the target is not met:**
- The base rate is 16%; the majority-class baseline is 84%.
- Five model families plateau at 0.82–0.85 AUC.
- Every configuration we found above 95% relied on leakage.

We report the honest figures and treat recall as a business threshold decision (§4.5) rather than inflating the metrics.

### 4.2b Protocol search: which protocol reproduces Table 1?
| Protocol | RF dept-mean accuracy | LR dept-mean accuracy | Mean abs. gap to Table 1 |
|---|---|---|---|
| Paper (published) | 0.977 | 0.946 | — |
| Correct (no leakage) | 0.842 | 0.863 | 0.403 |
| Leaky, one global model | 0.956 | 0.805 | 0.097 |
| **Leaky, one model per department** | **0.978** | 0.839 | **0.094** |

Per department, the closest protocol gives RF accuracy HR 1.000 / R&D 0.970 / Sales 0.965, against the paper's 0.994 / 0.979 / 0.983. The paper's headline Random Forest result is therefore reproduced numerically (0.978 vs 0.977), but only with duplicates leaking across the split. Exact equality per cell is impossible, because the paper publishes no seed, split or oversampling details. We deploy the leakage-free champion (§4.3).

### 4.5 Cost-sensitive threshold (supporting analysis)
- **Selected threshold:** 0.10, from training OOF predictions. Expected training-set saving vs no action: $1.84M.
- **Held-out validation:**
  - cost $270,000 at 0.10, vs $441,000 at 0.50 and $705,000 with no action;
  - recall on leavers rises from 38% to **81%**;
  - accuracy falls to 66%, the expected trade-off.

### 4.6 Department risk portfolio (supporting analysis)
| Department | n | Leavers | Low / Medium / High | Mean risk |
|---|---|---|---|---|
| HR | 15 | 2 | 14 / 1 / 0 | 10% |
| R&D | 197 | 29 | 175 / 18 / 4 | 13% |
| Sales | 82 | 16 | 63 / 10 / 9 | 22% |

24 of 47 test leavers fall in the Medium or High band.

### 4.7 Novelty results: model multiplicity is real
- The 200 plausible models have test ROC-AUC between 0.756 and 0.853 (mean 0.809; champion 0.822).
- They disagree (robustness < 0.9) on **17.8% of the 1,636 employee–action pairs**.
- For the champion's single best action per at-risk employee, the models agreed in every case. Disagreement concentrates in the secondary actions that a budget optimiser would otherwise buy.

### 4.8 Novelty results: robust vs single-model plans (294 held-out employees, R = $15k)
| Budget | Single-model CVaR<sub>5%</sub> | P(loss) | **Robust CVaR<sub>5%</sub>** | P(loss) | Robust spend |
|---|---|---|---|---|---|
| $10k | −$1,503 | 6.0% | **$860** | **0%** | $10.0k |
| $20k | −$1,994 | 4.5% | **$2,859** | **0%** | $20.0k |
| $30k | $1,190 | 1.0% | **$4,046** | **0%** | $30.0k |
| $45k | $2,980 | 0.5% | **$4,798** | **0%** | $45.0k |
| $60k | $4,327 | 0.5% | **$5,632** | **0%** | $60.0k |
| $80k | $3,894 | 1.0% | **$5,477** | **0%** | $66.0k |
| $100k | $1,650 | 2.0% | **$5,574** | **0%** | $67.5k |
| $150k | −$831 | 2.5% | **$5,574** | **0%** | $67.5k |

- At every budget the robust plan has the higher worst-case saving, and it lost money in none of the 200 models.
- The single-model plan's worst case gets *worse* beyond $60k, because it keeps buying actions with positive point estimates but uncertain effects. The robust plan stops at $67.5k.
- The price of robustness is small: at $60k the promised (point-estimate) saving is $25.7k vs $27.4k.
- **Backtest at $60k:** 16 of the 27 employees the robust plan targets actually left (59% vs a 16% base rate).
- **Small-team check:** for a 25-person low-risk team, every plan has a negative worst case, so the robust planner returns "hold the budget" instead of a loss-making plan.

### 4.9 Related work and novelty claim
| Work | Relation |
|---|---|
| Pratama et al. 2024 (base paper) | Prediction by department; no interventions, budget or uncertainty. |
| Counterfactual–Dialectical Optimization, MDPI *Information* 16(12):1053 (2025) | Prediction + causal inference + budget-constrained retention allocation. Its published abstract describes no optimisation against a set of plausible predictive models and no CVaR objective. |
| Employee Impact Budget Optimizer (GitHub, OctavioPB) | ILP retention budget with Monte Carlo forecast bands on synthetic data; a single fitted classifier, with uncertainty on forecasts, not on the model. |
| Artelt & Gregoriades 2023 (arXiv 2303.04579) | Counterfactual explanations for attrition; individual, single model. |
| ROAR; BetaRCE (arXiv 2408.04842); ElliCE (arXiv 2602.07674) | Counterfactuals robust to model change; per individual, no budget or portfolio. |
| Predictive churn and the Rashomon set (arXiv 2402.07745) | Measures disagreement among near-optimal models; no decision layer. |
| MDPI *Information* 17(3):308 | Leakage-free evaluation on IBM HR; prediction only. |
| hr-attrition-optimizer, workforce_attrition_project (GitHub) | Point-estimate retention optimisers. |
| m2cgen, sklearn-porter | Generic model-to-code export (our in-browser engine is a supporting feature, not claimed as novel). |
| Visier, Workday | Commercial flight-risk analytics; no published multiplicity-robust budget planning. |

**Claim.** In our literature and GitHub search we found no attrition work that combines (1) scoring every employee–action pair across an ensemble of plausible models, (2) reporting model agreement per recommendation, and (3) optimising the HR budget for the worst-case (CVaR) total saving. This is "not found in the prior work we searched", not a proof of absolute novelty. The cost-sensitive threshold, what-if recommendations, leakage audit, risk portfolio and browser engine are presented as supporting analyses, because similar ideas exist.

## 5. System design
- **`backend/app.py` (Flask):** `/health`, `/schema`, `/report`, `/cost-analysis`, `/predict`, `/actions`, `/plan` (novelty).
  - Validates presence, extra fields, types, numeric ranges and allowed categories.
  - Returns 400 with details for bad input, and a logged 500 for unexpected failures.
  - Each prediction includes the probability, risk band, cost-optimal action flag, the top-5 local drivers (model-agnostic: reset one feature at a time to its typical value) and up to three robust recommendations with model agreement, a reduction band, cost and a Robust/Fragile verdict.
  - `/plan` validates budget, costs and uploaded employees (up to 2,000) and returns both plans with stress tests in under 0.1 s for 294 employees.
- **`frontend/` (Angular 21) — "RetainIQ", an HR product rather than a report:** standalone components with signals, a sidebar shell and hash routing (deep links work on GitHub Pages).
  - **Dashboard:** workforce KPIs, "talk to these people first", risk by department, drivers and hotspots.
  - **Employee risk check:** all 35 columns, employee search, robust action cards with Apply & re-score, the 7 derived paper features.
  - **Team risk scan:** CSV drag-and-drop (parsed in the browser), filters, sorting, export.
  - **Retention planner (novelty):** budget, replacement-cost and agreement sliders, editable action costs, robust vs single-model comparison, stress-test histogram, worst-case-by-budget chart, CSV export.
  - **Model & research:** results vs the paper with the protocol search, novelty and prior work, cost/risk analyses, method and model card.
  - Charts are dependency-free SVG components; the design is responsive, with light/dark themes, reduced-motion support and accessible labels.
- **Engines:**
  - **Local:** the Flask API via `proxy.conf.json`, following the lab manual.
  - **GitHub Pages:** `engine/browser-model.ts` re-implements the exported pipeline (cleaning defaults, feature engineering, imputation, scaling, one-hot, logistic function, drivers, cost analysis), and `engine/robust-planner.ts` re-implements the 200-model planner.
  - The app chooses the engine automatically, and the user can switch.

## 6. Testing and CI/CD (evidence)
| Check | Command | Result |
|---|---|---|
| Direct inference | `python backend/test_pipeline.py` | PASS: local inference |
| Backend tests | `python -m pytest -q backend/tests` | **52 passed** |
| Frontend unit tests | `npx ng test --watch=false` | **15 passed** (probability parity to within 1e-6; identical plans) |
| Production build | `ng build --configuration production` | OK, ≈94 kB transferred |
| End-to-end (browser) | Flask + `ng serve` proxy: dashboard → Open employee → robust actions; planner via `POST /plan`; CSV upload of 25 employees → team scan → planner | 200 OK; invalid input → 400; API and browser plans agree ($2.9k vs −$2.0k worst case at $20k) |
| Responsive | 375 px mobile emulation, all 5 pages | no horizontal overflow |
| Static deployment simulation | production build under the `/repo/` base href, no backend | falls back to in-browser engine, predictions work |

**`ci.yml`** runs the following, uploading the report, charts and Angular build as artifacts:
1. pytest
2. `python ml/train.py` (full retrain)
3. pytest again on the fresh bundle
4. vitest
5. production build

**`pages.yml`** deploys the static build with the base href derived from the repository name.

## 7. Limitations and ethics
- **Data:** a single, small public dataset. HR has only 15 test employees, so per-department metrics have very wide uncertainty.
- **Causality:** recommendations are associations under the model, not causal effects. The robust planner protects against *model* uncertainty, not against confounding; a randomised pilot of the interventions would be needed to estimate causal effects. The same holds for cost figures, which are illustrative defaults.
- **Fairness:** protected attributes are inputs. A fairness audit (for example, equal opportunity across gender and age groups) is required before any real use. They are never recommended for change.
- **Use:** decision support only, never a sole basis for employment decisions. Probabilities are best read as relative risk.

## 8. Future work
- Causal effect estimates for the HR actions (pilot study or uplift modelling), combined with the robust planner.
- Probability calibration.
- Fairness metrics and mitigation.
- SHAP explanations for non-linear models.
- Drift monitoring.
- A hosted, authenticated API (`render.yaml` is provided).
- Validation on a second, real HR dataset.
