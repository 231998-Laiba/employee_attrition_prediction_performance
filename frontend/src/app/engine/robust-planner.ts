/**
 * Rashomon-Robust Retention Planner (project novelty), browser mirror of backend/robust_planner.py.
 *
 * 200 plausible models (bootstrap refits of the champion) share the champion's preprocessing. For every
 * employee x HR action it measures how many models agree the action lowers risk (robustness) and the
 * 5th-95th percentile band of the reduction. It then plans the budget to maximise the plan's CVaR-5% (average
 * net saving over the worst 5% of plausible models) with an iterated worst-case knapsack, and stress-tests the
 * robust and naive (point-estimate) plans across all models. Parity with Python is checked by robust-planner.spec.ts against planner-fixtures.json.
 */
import { BrowserModel, Raw, engineer, riskLevel, vectorize } from './browser-model';

export interface HrAction { id: string; label: string; feature: string; detail: string; cost?: number; cost_rate?: number }

export interface ActionOption {
  action: string; label: string; feature: string;
  current_value: string | number; suggested_value: string | number;
  cost: number; new_probability: number; risk_reduction: number;
  reduction_low: number; reduction_high: number; robustness: number;
  net_point: number; net_robust: number; reductions: number[];
}
export interface Evaluated { index: number; probability: number; options: ActionOption[] }

export interface PlanRow {
  row: number; employee_number: number | string | null; department: string; job_role: string;
  probability: number; action: string; label: string; cost: number; new_probability: number;
  risk_reduction: number; reduction_low: number; reduction_high: number; robustness: number;
  net_point: number; net_robust: number;
}
export interface Plan {
  objective: 'robust' | 'naive'; iterations: number; budget: number; spend: number; employees_targeted: number;
  expected_net_saving: number; fragile_actions: number;
  stress_test: { models: number; cvar05: number; p05: number; median: number; p95: number; mean: number; probability_of_loss: number; totals: number[] };
  plan: PlanRow[];
}
export interface PlanResult {
  cohort_size: number; budget: number; replacement_cost: number; min_robustness: number; models: number;
  mean_probability: number; robust: Plan; naive: Plan; engine?: 'api' | 'browser';
}
export interface RobustRecommendation {
  action: string; label: string; feature: string; current_value: string | number; suggested_value: string | number;
  new_probability: number; risk_reduction: number; new_risk_level: 'Low' | 'Medium' | 'High';
  reduction_low: number; reduction_high: number; robustness: number; verdict: 'robust' | 'fragile';
  cost: number; net_robust: number;
}

const HIKE_MAX = 25, TRAINING_MAX = 6;
const round = (x: number, d = 4) => Math.round(x * 10 ** d) / 10 ** d;
const r2 = (x: number) => Math.round(x * 100) / 100;

export function actions(m: BrowserModel): HrAction[] { return m.robust.actions; }

export function applyAction(id: string, x: Raw): Raw | null {
  const act = ACTION_FEATURE[id];
  const v = x[act];
  let next: string | number | null = null;
  if (id === 'no_overtime') next = v === 'Yes' ? 'No' : null;
  else if (id === 'reduce_travel') next = v === 'Travel_Frequently' ? 'Travel_Rarely' : null;
  else if (id === 'stock_options') next = Number(v) < 3 ? Number(v) + 1 : null;
  else if (id === 'salary_raise') next = Number(v) < HIKE_MAX ? Math.min(Number(v) + 5, HIKE_MAX) : null;
  else if (id === 'training') next = Number(v) < TRAINING_MAX ? Math.min(Number(v) + 2, TRAINING_MAX) : null;
  else if (id === 'work_life' || id === 'job_enrichment' || id === 'environment') next = Number(v) < 4 ? Number(v) + 1 : null;
  return next === null ? null : { ...x, [act]: next };
}
const ACTION_FEATURE: Record<string, string> = {
  no_overtime: 'OverTime', reduce_travel: 'BusinessTravel', stock_options: 'StockOptionLevel', salary_raise: 'PercentSalaryHike',
  training: 'TrainingTimesLastYear', work_life: 'WorkLifeBalance', job_enrichment: 'JobSatisfaction', environment: 'EnvironmentSatisfaction',
};

export function actionCost(m: BrowserModel, id: string, x: Raw, costs: Record<string, number> = {}): number {
  const a = m.robust.actions.find(z => z.id === id)!;
  if (a.cost_rate !== undefined) return r2(a.cost_rate * Number(x['MonthlyIncome']) * 12);
  return costs[id] ?? a.cost ?? 0;
}

/** numpy-style linear-interpolation quantile. */
export function quantile(values: number[], q: number): number {
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, s.length - 1);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function probs(m: BrowserModel, x: Raw): { champ: number; ens: number[] } {
  const v = vectorize(m, engineer(m, x));
  let z = m.intercept;
  for (let i = 0; i < v.length; i++) z += m.coef[i] * v[i];
  const W = m.robust.weights, b = m.robust.intercepts;
  const ens = new Array<number>(W.length);
  for (let k = 0; k < W.length; k++) {
    let zk = b[k];
    const w = W[k];
    for (let i = 0; i < v.length; i++) zk += w[i] * v[i];
    ens[k] = 1 / (1 + Math.exp(-zk));
  }
  return { champ: 1 / (1 + Math.exp(-z)), ens };
}

export function evaluate(m: BrowserModel, employees: Raw[], replacementCost: number, costs: Record<string, number> = {}): Evaluated[] {
  const [qLo, qHi] = m.robust.quantiles;
  return employees.map((x, index) => {
    const base = probs(m, x);
    const options: ActionOption[] = [];
    for (const a of m.robust.actions) {
      const changed = applyAction(a.id, x);
      if (!changed) continue;
      const p = probs(m, changed);
      const reductions = base.ens.map((v, k) => v - p.ens[k]);
      const delta = base.champ - p.champ;
      const lo = quantile(reductions, qLo), hi = quantile(reductions, qHi);
      const cost = actionCost(m, a.id, x, costs);
      options.push({
        action: a.id, label: a.label, feature: a.feature, current_value: x[a.feature], suggested_value: changed[a.feature],
        cost, new_probability: p.champ, risk_reduction: delta, reduction_low: lo, reduction_high: hi,
        robustness: reductions.filter(r => r > 0).length / reductions.length,
        net_point: r2(replacementCost * delta - cost), net_robust: r2(replacementCost * lo - cost), reductions,
      });
    }
    return { index, probability: base.champ, options };
  });
}

export function robustRecommendations(m: BrowserModel, x: Raw, topN = 3): RobustRecommendation[] {
  const opts = evaluate(m, [x], m.robust.replacement_cost)[0].options.filter(o => o.risk_reduction > 0);
  opts.sort((a, b) => (b.reduction_low - a.reduction_low) || (b.risk_reduction - a.risk_reduction));
  return opts.slice(0, Math.max(0, topN)).map(o => ({
    action: o.action, label: o.label, feature: o.feature, current_value: o.current_value, suggested_value: o.suggested_value,
    new_probability: round(o.new_probability), risk_reduction: round(o.risk_reduction), new_risk_level: riskLevel(m, o.new_probability),
    reduction_low: round(o.reduction_low), reduction_high: round(o.reduction_high), robustness: round(o.robustness),
    verdict: o.robustness >= m.robust.min_robustness && o.reduction_low > 0 ? 'robust' : 'fragile',
    cost: o.cost, net_robust: o.net_robust,
  }));
}

/** Exact multiple-choice knapsack (mirror of robust_planner._knapsack, same tie-breaking). */
export function knapsack(groups: [number, number][][], capacity: number): number[] {
  let dp = new Float64Array(capacity + 1);
  const choice: Int16Array[] = [];
  for (const opts of groups) {
    const next = Float64Array.from(dp);
    const ch = new Int16Array(capacity + 1).fill(-1);
    opts.forEach(([w, v], k) => {
      if (w > capacity) return;
      for (let u = w; u <= capacity; u++) {
        const cand = dp[u - w] + v;
        if (cand > next[u] + 1e-9) { next[u] = cand; ch[u] = k; }
      }
    });
    dp = next;
    choice.push(ch);
  }
  const picks = new Array<number>(groups.length).fill(-1);
  let u = capacity;
  for (let g = groups.length - 1; g >= 0; g--) {
    const k = choice[g][u];
    if (k >= 0) { picks[g] = k; u -= groups[g][k][0]; }
  }
  return picks;
}

const CVAR_ALPHA = 0.05, MAX_ITERATIONS = 15;

function cvar(totals: number[], k: number): number {
  const s = [...totals].sort((a, b) => a - b);
  let acc = 0;
  for (let i = 0; i < k; i++) acc += s[i];
  return acc / k;
}

function planTotals(picks: number[], candidates: ActionOption[][], replacementCost: number, B: number): number[] {
  const totals = new Array<number>(B).fill(0);
  picks.forEach((k, g) => {
    if (k < 0) return;
    const o = candidates[g][k];
    for (let b = 0; b < B; b++) totals[b] = totals[b] + (replacementCost * o.reductions[b] - o.cost);
  });
  return totals;
}

/** Mirror of robust_planner.make_plan: naive = point-estimate knapsack, robust = iterated worst-case (CVaR-5%) knapsack. */
export function makePlan(m: BrowserModel, evaluated: Evaluated[], employees: Raw[], budget: number, replacementCost: number,
  objective: 'robust' | 'naive', minRobustness: number): Plan {
  const unit = m.robust.budget_unit;
  const units = (c: number) => Math.ceil(c / unit - 1e-9);
  const capacity = Math.floor(budget / unit);
  const B = evaluated.find(e => e.options.length)?.options[0].reductions.length ?? 1;
  const kWorst = Math.max(1, Math.ceil(CVAR_ALPHA * B));
  let picks: number[], candidates: ActionOption[][], iterations = 1;
  if (objective === 'naive') {
    candidates = evaluated.map(e => e.options.filter(o => o.net_point > 0));
    picks = knapsack(candidates.map(c => c.map(o => [units(o.cost), o.net_point] as [number, number])), capacity);
  } else {
    const eligible = evaluated.map(e => e.options.filter(o => o.robustness >= minRobustness && o.risk_reduction > 0));
    let weights = new Array<number>(B).fill(1 / B);
    // Baseline: spending nothing has CVaR 0; a plan must beat doing nothing in the worst case.
    let best: { score: number; picks: number[]; keep: ActionOption[][] } = { score: 0, picks: new Array<number>(eligible.length).fill(-1), keep: eligible };
    for (let it = 0; it < MAX_ITERATIONS; it++) {
      iterations = it + 1;
      const groups: [number, number][][] = [], keep: ActionOption[][] = [];
      for (const c of eligible) {
        const g: [number, number][] = [], kk: ActionOption[] = [];
        for (const o of c) {
          let dot = 0;
          for (let b = 0; b < B; b++) dot += o.reductions[b] * weights[b];
          const value = r2(replacementCost * dot - o.cost);
          if (value > 0) { g.push([units(o.cost), value]); kk.push(o); }
        }
        groups.push(g); keep.push(kk);
      }
      const trial = knapsack(groups, capacity);
      const totals = planTotals(trial, keep, replacementCost, B);
      const score = cvar(totals, kWorst);
      if (score > best.score + 1e-9) best = { score, picks: trial, keep };
      const worst = totals.map((t, i) => [t, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, kWorst).map(t => t[1]);
      const target = new Array<number>(B).fill(0);
      for (const i of worst) target[i] = 1 / kWorst;
      const next = weights.map((w, i) => 0.5 * w + 0.5 * target[i]);
      const diff = Math.max(...next.map((w, i) => Math.abs(w - weights[i])));
      if (diff < 1e-12) break;
      weights = next;
    }
    picks = best.picks; candidates = best.keep;
  }
  const chosen: { g: number; o: ActionOption; emp: Raw }[] = [];
  picks.forEach((k, g) => { if (k >= 0) chosen.push({ g, o: candidates[g][k], emp: employees[evaluated[g].index] }); });
  const totals = chosen.length ? planTotals(picks, candidates, replacementCost, B) : [0];
  const sum = (f: (o: ActionOption) => number) => chosen.reduce((s, c) => s + f(c.o), 0);
  return {
    objective, iterations, budget, spend: r2(sum(o => o.cost)), employees_targeted: chosen.length,
    expected_net_saving: r2(sum(o => o.net_point)),
    stress_test: {
      models: chosen.length ? B : 0, cvar05: chosen.length ? r2(cvar(totals, kWorst)) : 0,
      p05: r2(quantile(totals, 0.05)), median: r2(quantile(totals, 0.5)), p95: r2(quantile(totals, 0.95)),
      mean: r2(totals.reduce((a, b) => a + b, 0) / totals.length),
      probability_of_loss: chosen.length ? round(totals.filter(t => t < 0).length / totals.length) : 0,
      totals: chosen.length ? totals.map(r2) : [],
    },
    fragile_actions: chosen.filter(c => c.o.robustness < m.robust.min_robustness).length,
    plan: chosen.sort((a, b) => (b.o.net_point - a.o.net_point) || (a.g - b.g)).map(({ g, o, emp }) => ({
      row: evaluated[g].index, employee_number: (emp['EmployeeNumber'] as number) ?? null,
      department: String(emp['Department']), job_role: String(emp['JobRole']), probability: round(evaluated[g].probability),
      action: o.action, label: o.label, cost: o.cost, new_probability: round(o.new_probability), risk_reduction: round(o.risk_reduction),
      reduction_low: round(o.reduction_low), reduction_high: round(o.reduction_high), robustness: round(o.robustness),
      net_point: o.net_point, net_robust: o.net_robust,
    })),
  };
}

export function planBoth(m: BrowserModel, employees: Raw[], budget: number, replacementCost: number,
  costs: Record<string, number> = {}, minRobustness = m.robust.min_robustness): PlanResult {
  const evaluated = evaluate(m, employees, replacementCost, costs);
  const mean = evaluated.reduce((s, e) => s + e.probability, 0) / Math.max(1, evaluated.length);
  return {
    cohort_size: employees.length, budget, replacement_cost: replacementCost, min_robustness: minRobustness,
    models: m.robust.weights.length, mean_probability: round(mean),
    robust: makePlan(m, evaluated, employees, budget, replacementCost, 'robust', minRobustness),
    naive: makePlan(m, evaluated, employees, budget, replacementCost, 'naive', minRobustness),
    engine: 'browser',
  };
}
