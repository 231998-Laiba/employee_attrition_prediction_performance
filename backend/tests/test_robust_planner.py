"""Tests for the novelty: Rashomon-robust retention recommendations and the risk-averse budget planner."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
import robust_planner as rp  # noqa: E402
from app import BUNDLE, COHORT, ENSEMBLE, FEATURES, app, risk_level  # noqa: E402

FIXTURE = json.loads((ROOT / "backend" / "tests" / "planner_fixtures.json").read_text(encoding="utf-8"))
REPORT = json.loads((ROOT / "docs" / "model_report.json").read_text(encoding="utf-8"))
PROTECTED = {"Age", "Gender", "MaritalStatus", "Education", "EducationField", "Department", "JobRole", "DistanceFromHome"}


@pytest.fixture()
def client():
    return app.test_client()


def test_all_35_dataset_columns_are_accepted():
    columns = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv", nrows=1).columns
    assert len(columns) == 35 and set(columns) - {"Attrition"} == set(FEATURES)
    assert set(BUNDLE["pipeline"].named_steps["clean"].dropped_columns_) == {
        "EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"}


def test_ensemble_has_200_plausible_models_in_one_feature_space():
    assert ENSEMBLE.W.shape[0] == 200 == len(ENSEMBLE.b)
    assert ENSEMBLE.W.shape[1] == len(BUNDLE["pipeline"].named_steps["model"].coef_[0])
    auc = REPORT["novelty"]["plausible_model_test_auc"]
    assert 0.7 < auc["min"] <= auc["mean"] <= auc["max"] < 0.95  # all plausible, none perfect


def test_actions_never_touch_protected_attributes():
    assert not PROTECTED & {a["feature"] for a in rp.ACTIONS}


def test_apply_action_rules():
    x = dict(COHORT[0], OverTime="Yes", BusinessTravel="Travel_Frequently", StockOptionLevel=3, WorkLifeBalance=4)
    assert rp.apply_action("no_overtime", x)["OverTime"] == "No"
    assert rp.apply_action("reduce_travel", x)["BusinessTravel"] == "Travel_Rarely"
    assert rp.apply_action("stock_options", x) is None       # already at the top level
    assert rp.apply_action("work_life", x) is None
    assert rp.apply_action("no_overtime", dict(x, OverTime="No")) is None
    assert rp.action_cost("salary_raise", x) == pytest.approx(0.05 * x["MonthlyIncome"] * 12)
    assert rp.action_cost("training", x, {"training": 123}) == 123


def test_quantile_matches_numpy():
    v = np.random.default_rng(0).normal(size=37)
    for q in (0.05, 0.5, 0.95):
        assert rp.quantile(v, q) == pytest.approx(np.quantile(v, q))


def test_knapsack_is_exact_against_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(25):
        groups = [[(int(rng.integers(1, 6)), float(rng.integers(1, 50))) for _ in range(int(rng.integers(0, 3)))]
                  for _ in range(5)]
        cap = int(rng.integers(0, 12))
        picks = rp._knapsack(groups, cap)
        got = sum(groups[g][k][1] for g, k in enumerate(picks) if k >= 0)
        assert sum(groups[g][k][0] for g, k in enumerate(picks) if k >= 0) <= cap
        best = 0.0
        for combo in itertools.product(*[[-1] + list(range(len(g))) for g in groups]):
            w = sum(groups[g][k][0] for g, k in enumerate(combo) if k >= 0)
            if w <= cap:
                best = max(best, sum(groups[g][k][1] for g, k in enumerate(combo) if k >= 0))
        assert got == pytest.approx(best)


def test_plan_respects_budget_robustness_and_one_action_per_employee():
    result = rp.plan_both(ENSEMBLE, COHORT, budget=50000)
    robust = result["robust"]
    assert robust["spend"] <= 50000
    rows = [p["row"] for p in robust["plan"]]
    assert len(rows) == len(set(rows))
    assert all(p["robustness"] >= rp.DEFAULT_MIN_ROBUSTNESS and p["risk_reduction"] > 0 for p in robust["plan"])
    assert robust["fragile_actions"] == 0
    assert result["naive"]["spend"] <= 50000
    # the robust plan is optimised for the worst case, so its CVaR-5% must beat the naive plan's
    assert robust["stress_test"]["cvar05"] > result["naive"]["stress_test"]["cvar05"]
    assert robust["stress_test"]["probability_of_loss"] <= result["naive"]["stress_test"]["probability_of_loss"]


def test_zero_budget_gives_empty_plan():
    result = rp.plan_both(ENSEMBLE, COHORT[:20], budget=0)
    assert result["robust"]["plan"] == [] and result["robust"]["spend"] == 0


def test_python_planner_reproduces_exported_fixture():
    """The TypeScript engine is tested against the same fixture, so both engines give the same plan."""
    got = rp.plan_both(ENSEMBLE, COHORT[: FIXTURE["cohort_rows"]], budget=FIXTURE["budget"])
    for key in ("robust", "naive"):
        exp = FIXTURE["plan"][key]
        assert [(p["row"], p["action"]) for p in got[key]["plan"]] == [(p["row"], p["action"]) for p in exp["plan"]]
        assert got[key]["stress_test"]["cvar05"] == pytest.approx(exp["stress_test"]["cvar05"], abs=0.05)
        assert got[key]["stress_test"]["p05"] == pytest.approx(exp["stress_test"]["p05"], abs=0.05)


def test_robust_recommendations_carry_uncertainty():
    high = max(COHORT, key=lambda x: float(ENSEMBLE.probabilities([x])[0][0]))
    recs = rp.robust_recommendations(ENSEMBLE, high, risk_level)
    assert recs
    for r in recs:
        assert r["reduction_low"] <= r["risk_reduction"] + 1e-9 or r["reduction_low"] <= r["reduction_high"]
        assert 0 <= r["robustness"] <= 1 and r["verdict"] in ("robust", "fragile")
        assert r["feature"] not in PROTECTED


def test_plan_endpoint_default_cohort(client):
    r = client.post("/plan", json={"budget": 30000})
    body = r.get_json()
    assert r.status_code == 200, body
    assert body["cohort_size"] == len(COHORT) and body["models"] == 200
    assert body["robust"]["spend"] <= 30000 and "stress_test" in body["naive"]


def test_plan_endpoint_uploaded_employees_without_constant_columns(client):
    employees = [{k: v for k, v in e.items() if k not in ("EmployeeCount", "Over18", "StandardHours")} for e in COHORT[:10]]
    r = client.post("/plan", json={"employees": employees, "budget": 20000, "action_costs": {"training": 500}})
    assert r.status_code == 200 and r.get_json()["cohort_size"] == 10


@pytest.mark.parametrize("body", [{"budget": -1}, {"budget": "lots"}, {"min_robustness": 2}, {"hack": 1},
                                  {"action_costs": {"bribe": 1}}, {"employees": []}, {"employees": [{"Age": 30}]}])
def test_plan_endpoint_rejects_bad_input(client, body):
    assert client.post("/plan", json=body).status_code == 400


def test_actions_endpoint(client):
    body = client.get("/actions").get_json()
    assert [a["id"] for a in body["actions"]] == rp.ACTION_IDS and body["models"] == 200


def test_predict_returns_robust_recommendations(client):
    high = max(COHORT, key=lambda x: float(ENSEMBLE.probabilities([x])[0][0]))
    body = client.post("/predict", json=high).get_json()
    assert body["risk_level"] in ("Medium", "High") and body["recommendations"]
    assert {"robustness", "reduction_low", "reduction_high", "verdict", "cost"} <= set(body["recommendations"][0])


@pytest.mark.parametrize("rows,budget", [(25, 60000), (60, 10000), (294, 150000)])
def test_robust_plan_never_worse_than_doing_nothing_in_worst_case(rows, budget):
    robust = rp.plan_both(ENSEMBLE, COHORT[:rows], budget=budget)["robust"]
    assert robust["stress_test"]["cvar05"] >= 0
    if robust["employees_targeted"] == 0:
        assert robust["spend"] == 0 and robust["plan"] == []
