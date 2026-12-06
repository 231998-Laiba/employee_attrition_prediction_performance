"""Employee Attrition Prediction API (Flask).

Endpoints
  GET  /health   liveness + model info
  GET  /schema   input schema (names, types, ranges, allowed categories)
  GET  /report   training metrics and top features
  GET/POST /cost-analysis  cost-sensitive decision threshold and estimated savings
  POST /predict  JSON object with the raw features -> prediction, probability, risk level and
                 Rashomon-robust retention actions (robustness across 200 plausible models)
  GET  /actions  catalogue of HR interventions and their default costs
  POST /plan     NOVELTY: risk-averse retention budget plan (robust vs naive) for a cohort of employees
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from cost_analysis import (
    DEFAULT_INTERVENTION_COST,
    DEFAULT_REPLACEMENT_COST,
    analyze_costs,
)
import robust_planner
from robust_planner import RobustEnsemble, plan_both, robust_recommendations

BASE = Path(__file__).resolve().parent
BUNDLE = joblib.load(BASE / "models" / "model_bundle.joblib")
MODEL = BUNDLE["pipeline"]
FEATURES: list[str] = BUNDLE["features"]
TASK = BUNDLE.get("task", "classification")
SCHEMA = {f["name"]: f for f in BUNDLE["schema"]}
REFERENCE = BUNDLE["reference"]
DECISION_THRESHOLD = BUNDLE["decision_threshold"]
COST_SUMMARY = BUNDLE["cost_analysis"]
REPORT_PATH = BASE.parent / "docs" / "model_report.json"
ENSEMBLE = RobustEnsemble.from_bundle(BUNDLE)
COHORT = BUNDLE["cohort"]

LOW, HIGH = BUNDLE.get("risk_bands", {}).get("low", 0.35), BUNDLE.get("risk_bands", {}).get("high", 0.60)  # risk bands on P(leave)
DISCLAIMER = "Educational prototype. Use as decision support, never as the sole basis for HR decisions."

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def fill_defaults(data: dict) -> dict:
    """Constant / ID columns (EmployeeCount, Over18, StandardHours, EmployeeNumber) may be omitted."""
    return {**{n: s["default"] for n, s in SCHEMA.items() if "default" in s and n not in data}, **data}


def validate(data: dict) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    problems = []
    for name, spec in SCHEMA.items():
        value = data[name]
        if spec["kind"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{name}: must be a number")
            elif not (spec["min"] <= value <= spec["max"]):
                problems.append(f"{name}: {value} outside allowed range {spec['min']} to {spec['max']}")
        else:
            allowed = [o["value"] for o in spec["options"]]
            if value not in allowed:
                problems.append(f"{name}: '{value}' not one of {allowed}")
    return problems


def risk_level(p: float) -> str:
    return "Low" if p < LOW else "Medium" if p < HIGH else "High"


def top_drivers(frame: pd.DataFrame, base_prob: float, k: int = 5) -> list[dict]:
    """Model-agnostic local explanation: reset one feature at a time to a typical value
    and measure how much the leaving-probability changes."""
    variants = []
    for f in FEATURES:
        row = frame.iloc[0].copy()
        row[f] = REFERENCE[f]
        variants.append(row)
    probs = MODEL.predict_proba(pd.DataFrame(variants, columns=FEATURES))[:, 1]
    impacts = [(f, base_prob - p) for f, p in zip(FEATURES, probs)]
    impacts.sort(key=lambda t: abs(t[1]), reverse=True)
    return [{"feature": f, "label": SCHEMA[f]["label"], "value": frame.iloc[0][f].item() if hasattr(frame.iloc[0][f], "item") else frame.iloc[0][f],
             "impact": round(float(d), 4), "direction": "raises risk" if d > 0 else "lowers risk"}
            for f, d in impacts[:k] if abs(d) > 1e-4]


@app.get("/health")
def health():
    return jsonify(status="ok", features=len(FEATURES), task=TASK, model=BUNDLE.get("model_name"),
                   model_version=BUNDLE.get("model_version"))


@app.get("/schema")
def schema():
    return jsonify(features=BUNDLE["schema"], class_labels=BUNDLE["class_labels"])


@app.get("/report")
def report():
    if not REPORT_PATH.exists():
        return jsonify(error="Report not generated yet. Run python ml/train.py"), 404
    return jsonify(json.loads(REPORT_PATH.read_text(encoding="utf-8")))


@app.route("/cost-analysis", methods=["GET", "POST"])
def cost_analysis():
    data = request.args.to_dict() if request.method == "GET" else request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    unknown = set(data) - {"replacement_cost", "intervention_cost"}
    if unknown:
        return jsonify(error="Unknown cost fields", fields=sorted(unknown)), 400

    costs = {}
    defaults = {
        "replacement_cost": DEFAULT_REPLACEMENT_COST,
        "intervention_cost": DEFAULT_INTERVENTION_COST,
    }
    for name, default in defaults.items():
        value = data.get(name, default)
        if isinstance(value, bool):
            return jsonify(error=f"{name} must be a finite non-negative number"), 400
        try:
            value = float(value)
        except (TypeError, ValueError):
            return jsonify(error=f"{name} must be a finite non-negative number"), 400
        if not math.isfinite(value) or value < 0:
            return jsonify(error=f"{name} must be a finite non-negative number"), 400
        costs[name] = value

    result = analyze_costs(COST_SUMMARY, **costs)
    return jsonify(**costs, **result)


@app.post("/predict")
def predict():
    start = time.perf_counter()
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    data = fill_defaults(data)
    missing = [f for f in FEATURES if f not in data]
    extra = [f for f in data if f not in FEATURES]
    if missing or extra:
        return jsonify(error="Input schema mismatch", missing=missing, extra=extra), 400
    problems = validate(data)
    if problems:
        return jsonify(error="Invalid input", details=problems), 400

    frame = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
    try:
        # --- inference block: replace for custom model architectures ---
        prob = float(MODEL.predict_proba(frame)[0, 1])
        label = int(MODEL.predict(frame)[0])
        current_risk = risk_level(prob)
        # Offer changes only when the existing prediction is not Low risk.
        recommendations = (
            robust_recommendations(ENSEMBLE, {f: data[f] for f in FEATURES}, risk_level)
            if current_risk in ("Medium", "High") else []
        )
        result = {
            "prediction": BUNDLE["class_labels"][label],
            "prediction_code": label,
            "task": TASK,
            "probability_leave": round(prob, 4),
            "probabilities": [round(1 - prob, 4), round(prob, 4)],
            "risk_level": current_risk,
            "action_recommended": (
                DECISION_THRESHOLD < 1 and prob >= DECISION_THRESHOLD
            ),
            "drivers": top_drivers(frame, prob),
            "recommendations": recommendations,
            "model": BUNDLE.get("model_name"),
            "model_version": BUNDLE.get("model_version"),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "disclaimer": DISCLAIMER,
        }
        app.logger.info("predict -> %s (p=%.3f, %s)", result["prediction"], prob, result["risk_level"])
        return jsonify(result)
    except (ValueError, TypeError) as exc:
        return jsonify(error="Invalid input", detail=str(exc)), 400
    except Exception:  # noqa: BLE001
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction processing failed"), 500


@app.get("/actions")
def actions():
    return jsonify(actions=robust_planner.ACTIONS, budget_unit=robust_planner.BUDGET_UNIT,
                   min_robustness=robust_planner.DEFAULT_MIN_ROBUSTNESS, models=int(ENSEMBLE.W.shape[0]),
                   default_budget=robust_planner.DEFAULT_BUDGET, cohort_size=len(COHORT))


def _number(data, name, default, lo, hi):
    value = data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a number between {lo} and {hi}")
    return float(value)


@app.post("/plan")
def plan():
    """Risk-averse retention budget plan. Body (all optional):
    {"budget": 60000, "replacement_cost": 15000, "min_robustness": 0.9,
     "action_costs": {"no_overtime": 4000, ...}, "employees": [ {raw features}, ... ]}"""
    data = request.get_json(silent=True)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    unknown = set(data) - {"budget", "replacement_cost", "min_robustness", "action_costs", "employees"}
    if unknown:
        return jsonify(error="Unknown fields", fields=sorted(unknown)), 400
    try:
        budget = _number(data, "budget", robust_planner.DEFAULT_BUDGET, 0, robust_planner.MAX_BUDGET)
        replacement = _number(data, "replacement_cost", robust_planner.DEFAULT_REPLACEMENT_COST, 0, 1_000_000)
        min_rob = _number(data, "min_robustness", robust_planner.DEFAULT_MIN_ROBUSTNESS, 0.5, 1)
        costs = data.get("action_costs", {})
        if not isinstance(costs, dict) or set(costs) - set(robust_planner.ACTION_IDS):
            raise ValueError(f"action_costs keys must be among {robust_planner.ACTION_IDS}")
        costs = {k: _number(costs, k, 0, 0, 1_000_000) for k in costs}
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    employees = data.get("employees", COHORT)
    if not isinstance(employees, list) or not 0 < len(employees) <= robust_planner.MAX_EMPLOYEES:
        return jsonify(error=f"employees must be a list of 1 to {robust_planner.MAX_EMPLOYEES} records"), 400
    rows, problems = [], []
    for i, e in enumerate(employees):
        if not isinstance(e, dict):
            problems.append(f"row {i + 1}: expected an object")
            continue
        e = fill_defaults({k: v for k, v in e.items() if k in SCHEMA})
        missing = [f for f in FEATURES if f not in e]
        errs = ([f"missing {', '.join(missing)}"] if missing else validate(e))
        problems += [f"row {i + 1}: {p}" for p in errs[:3]]
        rows.append(e)
    if problems:
        return jsonify(error="Invalid employees", details=problems[:20]), 400
    result = plan_both(ENSEMBLE, rows, budget, replacement, costs, min_rob)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
