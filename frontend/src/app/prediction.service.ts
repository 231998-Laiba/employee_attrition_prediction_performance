import { Injectable, inject, signal } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, catchError, firstValueFrom, from, map, of, timeout } from 'rxjs';
import * as engine from './engine/browser-model';
import type { BrowserModel, Raw } from './engine/browser-model';
import * as planner from './engine/robust-planner';
import type { HrAction, PlanResult, RobustRecommendation } from './engine/robust-planner';
export type { HrAction, PlanResult, Plan, PlanRow, RobustRecommendation } from './engine/robust-planner';

export interface Driver {
  feature: string;
  label: string;
  value: string | number;
  impact: number;
  direction: string;
}

export type Recommendation = RobustRecommendation;

export interface PredictionResponse {
  prediction: string;
  prediction_code: number;
  task: string;
  probability_leave: number;
  probabilities: number[];
  risk_level: 'Low' | 'Medium' | 'High';
  action_recommended: boolean;
  drivers: Driver[];
  recommendations: Recommendation[];
  model: string;
  model_version: string;
  latency_ms: number;
  disclaimer?: string;
  engine?: 'api' | 'browser';
}

export interface CostCurvePoint {
  threshold: number;
  false_negatives: number;
  false_positives: number;
  total_cost: number;
  no_action?: boolean;
}

export interface CostAnalysisResponse {
  replacement_cost: number;
  intervention_cost: number;
  optimal_threshold: number;
  expected_savings_vs_no_action: number;
  no_action_cost?: number;
  optimal_cost?: number;
  cost_curve: CostCurvePoint[];
}

export interface Metrics {
  accuracy: number;
  balanced_accuracy: number;
  roc_auc: number;
  pr_auc: number;
  precision_left: number;
  recall_left: number;
  f1_left: number;
  specificity: number;
  f1_weighted: number;
  precision_weighted: number;
  recall_weighted: number;
  mcc: number;
  confusion_matrix: number[][];
  n: number;
}

export interface DeptRow { department: string; n: number; leavers: number; auc: number | null; accuracy: number; precision: number; recall: number; f1: number }
export interface CvStat { mean: number; std: number; folds?: number[] }

export interface ModelMetrics extends Metrics {
  best_params: Record<string, number | string | null>;
  grid_size: number;
  cv: Record<string, CvStat>;
  cv_roc_auc: number;
  cv_accuracy: number;
  train_accuracy: number;
  overfit_gap: number;
  curves: { roc: number[][]; pr: number[][] };
  departments: DeptRow[];
}

export interface Protocol { overall: Metrics; departments: DeptRow[]; department_mean_accuracy: number }
export interface Rate { value: string | number; rate: number; n: number; left: number }

export interface ModelReport {
  project: string;
  champion: string;
  model_version: string;
  trained_at: string;
  selection: { rule: string; best_cv_model: string; standard_error: number; eligible: string[]; champion: string };
  paper: {
    citation: string; doi: string;
    table: { department: string; model: string; auc: number; accuracy: number; precision: number; recall: number }[];
    headline_accuracy: Record<string, number>;
  };
  dataset: {
    name: string; rows: number; raw_features: number; model_features: number; engineered_features: string[];
    left: number; stayed: number; attrition_rate: number; train_rows: number; test_rows: number; majority_baseline_accuracy: number;
  };
  replication: Record<string, Protocol>;
  leakage_audit: { test_rows_also_in_train: number; test_leavers_also_in_train: number; models: Record<string, Protocol> };
  models: Record<string, ModelMetrics>;
  nested_cv: Record<string, Record<string, CvStat>>;
  bootstrap_ci: { accuracy: number[]; roc_auc: number[]; f1_left: number[]; n_boot: number };
  sample500: { rows: number; test_rows: number; cv_roc_auc: number; accuracy: number; roc_auc: number; f1_left: number; recall_left: number };
  cost: {
    optimal_threshold: number; expected_savings_vs_no_action: number; replacement_cost: number; intervention_cost: number;
    validation: { threshold: number; test_metrics_at_threshold: Metrics; test_cost_at_threshold: number; test_cost_at_0_5: number; test_cost_no_action: number };
  };
  top_features: { feature: string; label: string; importance: number }[];
  coefficients: { feature: string; coefficient: number }[];
  samples: Record<string, Record<string, string | number>>;
  eda: Record<string, Rate[]> & { income_hist: { edges: number[]; left: number[]; stayed: number[] } };
  risk_management: { department: string; n: number; actual_leavers: number; Low: number; Medium: number; High: number; leavers_in_high_or_medium: number; mean_probability: number }[];
  risk_bands: { low: number; high: number };
  library_versions: Record<string, string>;
  paper_protocol: {
    closest: string; note: string;
    protocols: Record<string, { mean_abs_gap: number; rf_department_mean_accuracy: number; lr_department_mean_accuracy: number;
      departments: Record<string, DeptRow[]> }>;
  };
  novelty: {
    name: string; n_models: number;
    budget_curve: { budget: number; robust: CurvePoint; naive: CurvePoint }[]; plausible_model_test_auc: { min: number; max: number; mean: number };
    fragile_top_action_share: number; at_risk_employees: number; pairs_evaluated: number; fragile_pair_share: number;
    default_plan: { cohort_size: number; budget: number; replacement_cost: number; min_robustness: number; models: number;
      robust: PlanSummary; naive: PlanSummary };
    actions: HrAction[];
  };
}

export interface CurvePoint { spend: number; employees: number; expected: number; cvar05: number; p05: number; median: number; probability_of_loss: number }

export interface PlanSummary {
  spend: number; employees_targeted: number; expected_net_saving: number; fragile_actions: number;
  stress_test: { cvar05: number; p05: number; median: number; p95: number; mean: number; probability_of_loss: number; totals: number[] };
  backtest: { targeted: number; actual_leavers_targeted: number; leaver_rate_targeted: number; cohort_leaver_rate: number };
}

export type EngineMode = 'detecting' | 'api' | 'browser' | 'unavailable';

/**
 * Prediction gateway.
 * - Local development: calls Flask through the Angular dev proxy (/api -> http://127.0.0.1:5000), per the lab manual.
 * - GitHub Pages (no Python): runs the exported, parity-tested pipeline in the browser.
 */
@Injectable({ providedIn: 'root' })
export class PredictionService {
  private http = inject(HttpClient);
  private model: BrowserModel | null = null;
  readonly mode = signal<EngineMode>('detecting');
  readonly isLocalHost = ['localhost', '127.0.0.1'].includes(window.location.hostname);

  /** Decide which engine to use: Flask when reachable locally, otherwise the in-browser model. */
  async init(): Promise<EngineMode> {
    if (this.isLocalHost) {
      const ok = await firstValueFrom(
        this.http.get<{ status: string }>('/api/health').pipe(timeout(2500), map(r => r?.status === 'ok'), catchError(() => of(false))),
      );
      if (ok) { this.mode.set('api'); this.loadBrowserModel(); return 'api'; }
    }
    const loaded = await this.loadBrowserModel();
    this.mode.set(loaded ? 'browser' : 'unavailable');
    return this.mode();
  }

  private async loadBrowserModel(): Promise<boolean> {
    if (this.model) return true;
    try {
      this.model = await firstValueFrom(this.http.get<BrowserModel>('model-browser.json'));
      return true;
    } catch {
      return false;
    }
  }

  setMode(mode: 'api' | 'browser') { this.mode.set(mode); }
  hasBrowserModel() { return this.model !== null; }

  predict(payload: Record<string, string | number>): Observable<PredictionResponse> {
    if (this.mode() === 'api') {
      return this.http.post<PredictionResponse>('/api/predict', payload).pipe(map(r => ({ ...r, engine: 'api' as const })));
    }
    return from(this.withModel(m => engine.predict(m, payload)));
  }

  costAnalysis(replacementCost: number, interventionCost: number): Observable<CostAnalysisResponse> {
    if (this.mode() === 'api') {
      return this.http.post<CostAnalysisResponse>('/api/cost-analysis', {
        replacement_cost: replacementCost, intervention_cost: interventionCost,
      });
    }
    return from(this.withModel(m => engine.costAnalysis(m, replacementCost, interventionCost)));
  }

  /** NOVELTY: risk-averse retention budget plan (Flask POST /plan, or the in-browser mirror). */
  plan(employees: Raw[] | null, budget: number, replacementCost: number, costs: Record<string, number>, minRobustness: number): Observable<PlanResult> {
    if (this.mode() === 'api') {
      const body: Record<string, unknown> = { budget, replacement_cost: replacementCost, action_costs: costs, min_robustness: minRobustness };
      if (employees) body['employees'] = employees;
      return this.http.post<PlanResult>('/api/plan', body).pipe(map(r => ({ ...r, engine: 'api' as const })));
    }
    return from(this.withModel(m => planner.planBoth(m, employees ?? m.cohort, budget, replacementCost, costs, minRobustness)));
  }

  /** Demo workforce (held-out employees) + model, for batch scoring in the browser. */
  async model$(): Promise<BrowserModel> {
    return this.withModel(m => m);
  }

  /** Static JSON shipped with the site, so dashboards also work on GitHub Pages. */
  report(): Observable<ModelReport> {
    return this.http.get<ModelReport>('model-report.json');
  }

  private async withModel<T>(fn: (m: BrowserModel) => T): Promise<T> {
    if (!(await this.loadBrowserModel()) || !this.model) throw new Error('Browser model could not be loaded.');
    return fn(this.model);
  }
}
