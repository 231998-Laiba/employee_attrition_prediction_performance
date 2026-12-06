"""Rashomon-Robust Retention Planner - the project's novelty.

Problem with ordinary "what-if" retention advice (and with budget optimisers built on it):
the advice comes from ONE fitted model. Many other models fit the same data almost equally well
(the Rashomon effect / model multiplicity). They often disagree on whether a given action will
lower a given employee's risk. A plan built on one model's point estimates can therefore promise
savings that disappear under an equally plausible model.

This module plans retention spending so that it holds up across many plausible models:

1. Plausible-model ensemble. ml/train.py refits the champion classifier on B bootstrap resamples
   of the training split, keeping the champion's fitted preprocessing, so all B models share one
   feature space. Each is a plausible alternative to the champion.
2. Robust action evaluation. For every employee and HR action (end overtime, cut travel, stock
   options, raise, training, flexible schedule, role enrichment, climate), it computes the risk
   reduction under all B models. It reports:
     - robustness: the share of models in which the action lowers risk,
     - a 90% band (5th to 95th percentile) of the risk reduction,
     - cautious net value: replacement cost x the 5th-percentile reduction, minus the action cost.
3. Risk-averse budget plan. It picks at most one action per employee, within the HR budget, to
   maximise the plan's CVaR-5%: the average total net saving over the worst 5% of the B plausible
   models. Only actions robust in at least `min_robustness` of models are eligible. The solver is
   an iterated worst-case knapsack. It starts by weighting every model equally, then repeats:
     a. solve an exact multiple-choice knapsack (dynamic programming in $250 steps) on
        scenario-weighted values;
     b. find the models where the current plan does worst;
     c. move half the weight onto those models.
   It keeps the plan with the best CVaR. Because the objective is the portfolio's own worst case,
   the planner exploits diversification, and it stops spending once extra actions only add risk.
4. Portfolio stress test. Each plan, robust or naive (a knapsack on the champion's point
   estimates, as single-model optimisers do), is re-scored under all B models. This gives the
   distribution of total net savings: the worst 5%, CVaR, median, and the chance the plan loses
   money.

Interventions are modelled as feature changes under an associational model. They show what the
model expects, not proven causal effects, and they are meant as decision support only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

QUANTILE_LOW, QUANTILE_HIGH = 0.05, 0.95
DEFAULT_MIN_ROBUSTNESS = 0.9
CVAR_ALPHA = 0.05
MAX_ITERATIONS = 15
DEFAULT_REPLACEMENT_COST = 15000
DEFAULT_BUDGET = 60000
BUDGET_UNIT = 250            # knapsack resolution in dollars (costs are rounded UP to this unit)
MAX_BUDGET = 2_000_000
MAX_EMPLOYEES = 2000

# HR-controllable interventions. "cost" is a default one-off cost in USD (editable by HR);
# the salary raise is priced per employee as rate x annual income.
ACTIONS = [
    {"id": "no_overtime", "label": "End mandatory overtime", "feature": "OverTime", "cost": 4000,
     "detail": "Rebalance workload or backfill hours so overtime is no longer required."},
    {"id": "reduce_travel", "label": "Cut frequent travel", "feature": "BusinessTravel", "cost": 1500,
     "detail": "Move from frequent to occasional business travel."},
    {"id": "stock_options", "label": "Grant stock options", "feature": "StockOptionLevel", "cost": 2500,
     "detail": "Raise the stock option level by one step."},
    {"id": "salary_raise", "label": "5% salary raise", "feature": "PercentSalaryHike", "cost_rate": 0.05,
     "detail": "Add 5 points to the salary hike. Cost = 5% of annual income."},
    {"id": "training", "label": "Training plan", "feature": "TrainingTimesLastYear", "cost": 1000,
     "detail": "Two extra training sessions this year."},
    {"id": "work_life", "label": "Flexible / hybrid schedule", "feature": "WorkLifeBalance", "cost": 2000,
     "detail": "Improve work-life balance by one level."},
    {"id": "job_enrichment", "label": "Role enrichment and mentoring", "feature": "JobSatisfaction", "cost": 1500,
     "detail": "Raise job satisfaction by one level through scope, recognition and mentoring."},
    {"id": "environment", "label": "Team and workspace climate", "feature": "EnvironmentSatisfaction", "cost": 1000,
     "detail": "Raise environment satisfaction by one level."},
]
ACTION_IDS = [a["id"] for a in ACTIONS]
ACTION_BY_ID = {a["id"]: a for a in ACTIONS}
HIKE_MAX, TRAINING_MAX = 25, 6


def apply_action(action_id: str, x: dict) -> dict | None:
    """Return a changed copy of employee `x`, or None if the action does not apply to them."""
    v = x.get(ACTION_BY_ID[action_id]["feature"])
    new = None
    if action_id == "no_overtime":
        new = "No" if v == "Yes" else None
    elif action_id == "reduce_travel":
        new = "Travel_Rarely" if v == "Travel_Frequently" else None
    elif action_id == "stock_options":
        new = int(v) + 1 if int(v) < 3 else None
    elif action_id == "salary_raise":
        new = min(int(v) + 5, HIKE_MAX) if int(v) < HIKE_MAX else None
    elif action_id == "training":
        new = min(int(v) + 2, TRAINING_MAX) if int(v) < TRAINING_MAX else None
    elif action_id in ("work_life", "job_enrichment", "environment"):
        new = int(v) + 1 if int(v) < 4 else None
    if new is None:
        return None
    changed = dict(x)
    changed[ACTION_BY_ID[action_id]["feature"]] = new
    return changed


def action_cost(action_id: str, x: dict, costs: dict | None = None) -> float:
    a = ACTION_BY_ID[action_id]
    if "cost_rate" in a:
        return round(float(a["cost_rate"]) * float(x["MonthlyIncome"]) * 12, 2)
    return float((costs or {}).get(action_id, a["cost"]))


def quantile(values: np.ndarray, q: float) -> float:
    """Linear-interpolation quantile (numpy's default), mirrored exactly in the browser engine."""
    s = np.sort(np.asarray(values, dtype=float))
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


class RobustEnsemble:
    """Champion pipeline + B bootstrap-refitted linear models that share its fitted preprocessing."""

    def __init__(self, pipeline, weights, intercepts, features):
        self.pipeline = pipeline
        self.featurize = pipeline[:-1]
        self.W = np.asarray(weights, dtype=float)          # (B, d)
        self.b = np.asarray(intercepts, dtype=float)       # (B,)
        self.features = list(features)

    @classmethod
    def from_bundle(cls, bundle):
        r = bundle["robust"]
        return cls(bundle["pipeline"], r["weights"], r["intercepts"], bundle["features"])

    def probabilities(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        """Return (champion P(leave) of shape (n,), ensemble P(leave) of shape (n, B))."""
        frame = pd.DataFrame([[r[f] for f in self.features] for r in rows], columns=self.features)
        X = np.asarray(self.featurize.transform(frame), dtype=float)
        champ = self.pipeline[-1].predict_proba(X)[:, 1]
        ens = 1.0 / (1.0 + np.exp(-(X @ self.W.T + self.b)))
        return champ, ens


def evaluate(ensemble: RobustEnsemble, employees: list[dict], replacement_cost: float = DEFAULT_REPLACEMENT_COST,
             costs: dict | None = None) -> list[dict]:
    """Score every applicable (employee, action) pair under the champion and all B plausible models."""
    rows, index = [], []
    for i, x in enumerate(employees):
        rows.append(x)
        index.append((i, None))
        for aid in ACTION_IDS:
            changed = apply_action(aid, x)
            if changed is not None:
                rows.append(changed)
                index.append((i, aid))
    champ, ens = ensemble.probabilities(rows)
    out = [{"index": i, "probability": 0.0, "options": []} for i in range(len(employees))]
    base = {}
    for k, (i, aid) in enumerate(index):
        if aid is None:
            base[i] = k
            out[i]["probability"] = float(champ[k])
            continue
        k0 = base[i]
        reductions = ens[k0] - ens[k]
        delta = float(champ[k0] - champ[k])
        lo, hi = quantile(reductions, QUANTILE_LOW), quantile(reductions, QUANTILE_HIGH)
        cost = action_cost(aid, employees[i], costs)
        out[i]["options"].append({
            "action": aid, "label": ACTION_BY_ID[aid]["label"], "feature": ACTION_BY_ID[aid]["feature"],
            "current_value": employees[i][ACTION_BY_ID[aid]["feature"]],
            "suggested_value": rows[k][ACTION_BY_ID[aid]["feature"]],
            "cost": cost, "new_probability": float(champ[k]), "risk_reduction": delta,
            "reduction_low": lo, "reduction_high": hi, "robustness": float(np.mean(reductions > 0)),
            "net_point": round(replacement_cost * delta - cost, 2),
            "net_robust": round(replacement_cost * lo - cost, 2),
            "_reductions": reductions,
        })
    return out


def robust_recommendations(ensemble: RobustEnsemble, employee: dict, risk_level, top_n: int = 3,
                           replacement_cost: float = DEFAULT_REPLACEMENT_COST, costs: dict | None = None,
                           min_robustness: float = DEFAULT_MIN_ROBUSTNESS) -> list[dict]:
    """Actions that lower the champion's risk, ranked by their GUARANTEED (5th-percentile) reduction."""
    options = [o for o in evaluate(ensemble, [employee], replacement_cost, costs)[0]["options"] if o["risk_reduction"] > 0]
    options.sort(key=lambda o: (o["reduction_low"], o["risk_reduction"]), reverse=True)
    return [{
        "action": o["action"], "label": o["label"], "feature": o["feature"],
        "current_value": o["current_value"], "suggested_value": o["suggested_value"],
        "new_probability": round(o["new_probability"], 4), "risk_reduction": round(o["risk_reduction"], 4),
        "new_risk_level": risk_level(o["new_probability"]),
        "reduction_low": round(o["reduction_low"], 4), "reduction_high": round(o["reduction_high"], 4),
        "robustness": round(o["robustness"], 4),
        "verdict": "robust" if o["robustness"] >= min_robustness and o["reduction_low"] > 0 else "fragile",
        "cost": o["cost"], "net_robust": o["net_robust"],
    } for o in options[:max(0, top_n)]]


def _knapsack(values: list[list[tuple[int, float]]], capacity: int) -> list[int]:
    """Multiple-choice knapsack: at most one (weight, value) option per group, maximise total value.

    Returns the chosen option position per group (-1 = none). Ties keep the earlier decision, so the
    browser mirror reproduces the same plan.
    """
    dp = np.zeros(capacity + 1)
    choice = np.full((len(values), capacity + 1), -1, dtype=np.int16)
    for g, opts in enumerate(values):
        new = dp.copy()
        ch = choice[g]
        for k, (w, v) in enumerate(opts):
            if w > capacity:
                continue
            cand = dp[: capacity + 1 - w] + v
            better = cand > new[w:] + 1e-9
            new[w:][better] = cand[better]
            ch[w:][better] = k
        dp = new
    picks, u = [-1] * len(values), capacity
    for g in range(len(values) - 1, -1, -1):
        k = int(choice[g][u])
        if k >= 0:
            picks[g] = k
            u -= values[g][k][0]
    return picks


def _units(cost: float) -> int:
    return int(math.ceil(cost / BUDGET_UNIT - 1e-9))


def _cvar(totals: np.ndarray, k: int) -> float:
    """Mean of the k smallest totals, summed in sorted order (mirrored in the browser engine)."""
    s = sorted(float(t) for t in totals)
    acc = 0.0
    for v in s[:k]:
        acc += v
    return acc / k


def _plan_totals(picks, candidates, replacement_cost, n_models):
    totals = np.zeros(n_models)
    for g, k in enumerate(picks):
        if k >= 0:
            o = candidates[g][k]
            totals = totals + (replacement_cost * o["_reductions"] - o["cost"])
    return totals


def make_plan(evaluated: list[dict], employees: list[dict], budget: float, replacement_cost: float,
              objective: str = "robust", min_robustness: float = DEFAULT_MIN_ROBUSTNESS) -> dict:
    """Choose one action per employee (or none) within `budget`.

    objective="robust": maximise CVaR-5% of total net saving across the plausible models (robust actions only).
    objective="naive":  maximise the champion's point-estimate net saving (what single-model optimisers do).
    """
    capacity = int(budget // BUDGET_UNIT)
    n_models = next((len(o["_reductions"]) for e in evaluated for o in e["options"]), 1)
    k_worst = max(1, int(math.ceil(CVAR_ALPHA * n_models)))
    if objective == "naive":
        candidates = [[o for o in e["options"] if o["net_point"] > 0] for e in evaluated]
        picks = _knapsack([[(_units(o["cost"]), o["net_point"]) for o in c] for c in candidates], capacity)
        iterations = 1
    else:
        candidates = [[o for o in e["options"] if o["robustness"] >= min_robustness and o["risk_reduction"] > 0]
                      for e in evaluated]
        weights = np.full(n_models, 1.0 / n_models)
        # Baseline: spending nothing has CVaR 0. A plan is only returned if its worst case beats doing nothing.
        best, iterations = (0.0, [-1] * len(candidates), candidates), 0
        for it in range(MAX_ITERATIONS):
            iterations = it + 1
            groups, keep = [], []
            for c in candidates:
                g, kk = [], []
                for o in c:
                    value = round(float(replacement_cost * np.dot(o["_reductions"], weights) - o["cost"]), 2)
                    if value > 0:
                        g.append((_units(o["cost"]), value))
                        kk.append(o)
                groups.append(g)
                keep.append(kk)
            trial = _knapsack(groups, capacity)
            totals = _plan_totals(trial, keep, replacement_cost, n_models)
            score = _cvar(totals, k_worst)
            if score > best[0] + 1e-9:
                best = (score, trial, keep)
            worst = np.argsort(totals, kind="stable")[:k_worst]
            target = np.zeros(n_models)
            target[worst] = 1.0 / k_worst
            new_weights = 0.5 * weights + 0.5 * target
            if float(np.max(np.abs(new_weights - weights))) < 1e-12:
                break
            weights = new_weights
        _, picks, candidates = best

    chosen = [(g, candidates[g][k], employees[evaluated[g]["index"]]) for g, k in enumerate(picks) if k >= 0]
    totals = _plan_totals(picks, candidates, replacement_cost, n_models) if chosen else np.zeros(1)
    spend = float(sum(o["cost"] for _, o, _ in chosen))
    return {
        "objective": objective, "iterations": iterations,
        "budget": float(budget), "spend": round(spend, 2), "employees_targeted": len(chosen),
        "expected_net_saving": round(float(sum(o["net_point"] for _, o, _ in chosen)), 2),
        "stress_test": {
            "models": int(n_models) if chosen else 0,
            "cvar05": round(_cvar(totals, k_worst), 2) if chosen else 0.0,
            "p05": round(quantile(totals, 0.05), 2), "median": round(quantile(totals, 0.5), 2),
            "p95": round(quantile(totals, 0.95), 2), "mean": round(float(np.mean(totals)), 2),
            "probability_of_loss": round(float(np.mean(totals < 0)), 4) if chosen else 0.0,
            "totals": [round(float(t), 2) for t in totals] if chosen else [],
        },
        "fragile_actions": sum(1 for _, o, _ in chosen if o["robustness"] < DEFAULT_MIN_ROBUSTNESS),
        "plan": [{
            "row": evaluated[g]["index"], "employee_number": emp.get("EmployeeNumber"),
            "department": emp.get("Department"), "job_role": emp.get("JobRole"),
            "probability": round(evaluated[g]["probability"], 4), "action": o["action"], "label": o["label"],
            "cost": o["cost"], "new_probability": round(o["new_probability"], 4),
            "risk_reduction": round(o["risk_reduction"], 4), "reduction_low": round(o["reduction_low"], 4),
            "reduction_high": round(o["reduction_high"], 4), "robustness": round(o["robustness"], 4),
            "net_point": o["net_point"], "net_robust": o["net_robust"],
        } for g, o, emp in sorted(chosen, key=lambda t: (-t[1]["net_point"], t[0]))],
    }


def plan_both(ensemble: RobustEnsemble, employees: list[dict], budget: float = DEFAULT_BUDGET,
              replacement_cost: float = DEFAULT_REPLACEMENT_COST, costs: dict | None = None,
              min_robustness: float = DEFAULT_MIN_ROBUSTNESS) -> dict:
    """Robust plan and naive point-estimate plan for the same cohort, both stress-tested."""
    evaluated = evaluate(ensemble, employees, replacement_cost, costs)
    probs = [e["probability"] for e in evaluated]
    return {
        "cohort_size": len(employees), "budget": float(budget), "replacement_cost": float(replacement_cost),
        "min_robustness": float(min_robustness), "models": int(ensemble.W.shape[0]),
        "mean_probability": round(float(np.mean(probs)), 4) if probs else 0.0,
        "robust": make_plan(evaluated, employees, budget, replacement_cost, "robust", min_robustness),
        "naive": make_plan(evaluated, employees, budget, replacement_cost, "naive", min_robustness),
    }
