import modelJson from '../../../public/model-browser.json';
import fx from './planner-fixtures.json';
import { BrowserModel } from './browser-model';
import { applyAction, knapsack, planBoth, quantile, robustRecommendations } from './robust-planner';

const model = modelJson as unknown as BrowserModel;
type FxPlan = { plan: { row: number; action: string }[]; spend: number; expected_net_saving: number; stress_test: { cvar05: number; p05: number } };
const fixture = fx as unknown as { cohort_rows: number; budget: number; plan: { robust: FxPlan; naive: FxPlan }; recommendations: { action: string; robustness: number }[] };

describe('Rashomon-robust retention planner (parity with Python)', () => {
  it('ships 200 plausible models in the champion feature space', () => {
    expect(model.robust.weights.length).toBe(200);
    expect(model.robust.weights[0].length).toBe(model.coef.length);
    expect(model.cohort.length).toBeGreaterThan(200);
  });

  it('reproduces the Python robust and naive plans exactly', () => {
    const got = planBoth(model, model.cohort.slice(0, fixture.cohort_rows), fixture.budget, model.robust.replacement_cost);
    for (const k of ['robust', 'naive'] as const) {
      expect(got[k].plan.map(p => [p.row, p.action])).toEqual(fixture.plan[k].plan.map(p => [p.row, p.action]));
      expect(got[k].spend).toBeCloseTo(fixture.plan[k].spend, 2);
      expect(Math.abs(got[k].stress_test.cvar05 - fixture.plan[k].stress_test.cvar05)).toBeLessThan(0.05);
      expect(Math.abs(got[k].stress_test.p05 - fixture.plan[k].stress_test.p05)).toBeLessThan(0.05);
    }
  });

  it('robust plan beats the naive plan in the worst case and respects the budget', () => {
    const got = planBoth(model, model.cohort, 50000, model.robust.replacement_cost);
    expect(got.robust.spend).toBeLessThanOrEqual(50000);
    expect(got.robust.stress_test.cvar05).toBeGreaterThan(got.naive.stress_test.cvar05);
    expect(got.robust.fragile_actions).toBe(0);
    expect(new Set(got.robust.plan.map(p => p.row)).size).toBe(got.robust.plan.length);
  });

  it('reproduces the Python robust recommendations', () => {
    // the fixture was made for the highest-risk held-out employee
    const best = model.cohort.map(x => ({ x, r: robustRecommendations(model, x) })).find(z => z.r.length && z.r[0].action === fixture.recommendations[0].action
      && Math.abs(z.r[0].robustness - fixture.recommendations[0].robustness) < 1e-9);
    expect(best).toBeTruthy();
  });

  it('knapsack is exact on a small instance', () => {
    const groups: [number, number][][] = [[[2, 5], [3, 7]], [[1, 4]], [[4, 9], [1, 1]]];
    const picks = knapsack(groups, 5);
    const value = picks.reduce((s, k, g) => s + (k >= 0 ? groups[g][k][1] : 0), 0);
    expect(value).toBe(13); // best within weight 5: (4, 9) + (1, 4)
  });

  it('actions never change protected attributes and respect limits', () => {
    const x = { ...model.cohort[0], OverTime: 'Yes', StockOptionLevel: 3 };
    expect(applyAction('no_overtime', x)?.['OverTime']).toBe('No');
    expect(applyAction('stock_options', x)).toBeNull();
    for (const a of model.robust.actions) expect(['Age', 'Gender', 'MaritalStatus', 'Department', 'JobRole']).not.toContain(a.feature);
  });

  it('quantile matches numpy linear interpolation', () => {
    expect(quantile([1, 2, 3, 4, 5], 0.05)).toBeCloseTo(1.2);
    expect(quantile([5, 1, 3], 0.5)).toBe(3);
  });
});
