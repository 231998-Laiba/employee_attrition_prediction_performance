import { Component, OnInit, computed, effect, inject, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { RouterLink } from '@angular/router';
import { PlanResult, PredictionService } from '../prediction.service';
import { AppState, download, money, shortDept } from '../state';
import { Reveal } from '../ui/directives';

@Component({
  selector: 'page-planner',
  imports: [DecimalPipe, RouterLink, Reveal],
  templateUrl: './planner.html',
})
export class PlannerPage implements OnInit {
  private api = inject(PredictionService);
  readonly state = inject(AppState);
  readonly money = money;
  readonly shortDept = shortDept;

  budget = signal(60000);
  replacement = signal(15000);
  minRobustness = signal(0.9);
  costs = signal<Record<string, number>>({});
  showCosts = signal(false);
  result = signal<PlanResult | null>(null);
  running = signal(false);
  error = signal('');
  view = signal<'robust' | 'naive'>('robust');
  private timer: ReturnType<typeof setTimeout> | null = null;

  actions = computed(() => this.state.model()?.robust.actions ?? this.state.report()?.novelty.actions ?? []);
  plan = computed(() => { const r = this.result(); return r ? r[this.view()] : null; });
  curve = computed(() => this.state.report()?.novelty.budget_curve ?? []);
  novelty = computed(() => this.state.report()?.novelty ?? null);

  /** Histogram of total net saving across the plausible models, robust vs naive. */
  hist = computed(() => {
    const r = this.result();
    if (!r) return null;
    const a = r.robust.stress_test.totals, b = r.naive.stress_test.totals;
    const all = [...a, ...b];
    if (!all.length) return null;
    const lo = Math.min(0, ...all), hi = Math.max(...all), bins = 24, w = (hi - lo) / bins || 1;
    const count = (v: number[]) => { const c = new Array(bins).fill(0); for (const x of v) c[Math.min(bins - 1, Math.floor((x - lo) / w))]++; return c; };
    const ca = count(a), cb = count(b), max = Math.max(1, ...ca, ...cb);
    const X = (v: number) => 40 + ((v - lo) / (hi - lo || 1)) * 580;
    return {
      bars: ca.map((c, i) => ({ x: 40 + i * (580 / bins), w: 580 / bins - 2, robust: (c / max) * 150, naive: (cb[i] / max) * 150 })),
      zero: X(0), lo, hi, X,
      robustP: X(r.robust.stress_test.p05), naiveP: X(r.naive.stress_test.p05),
      ticks: [lo, lo + (hi - lo) / 2, hi].map(v => ({ x: X(v), label: money(v) })),
    };
  });

  /** Worst-5% saving by budget for the demo workforce (from training). */
  curveChart = computed(() => {
    const c = this.curve();
    if (!c.length) return null;
    const maxB = Math.max(...c.map(p => p.budget));
    const vals = c.flatMap(p => [p.robust.cvar05, p.naive.cvar05]);
    const lo = Math.min(0, ...vals), hi = Math.max(...vals);
    const X = (b: number) => 50 + (b / maxB) * 560, Y = (v: number) => 190 - ((v - lo) / (hi - lo || 1)) * 160;
    const path = (k: 'robust' | 'naive') => c.map((p, i) => `${i ? 'L' : 'M'}${X(p.budget).toFixed(1)} ${Y(p[k].cvar05).toFixed(1)}`).join(' ');
    return { robust: path('robust'), naive: path('naive'), zero: Y(0), pts: c.map(p => ({ x: X(p.budget), yr: Y(p.robust.cvar05), yn: Y(p.naive.cvar05), label: money(p.budget) })) };
  });

  constructor() {
    effect(() => {
      // re-plan whenever inputs, the workforce or the engine change
      this.budget(); this.replacement(); this.minRobustness(); this.costs(); this.state.workforce(); this.api.mode();
      this.schedule();
    });
  }

  ngOnInit() {
    const m = this.state.model();
    if (m) this.budget.set(m.robust.default_budget);
  }

  schedule() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.run(), 250);
  }

  run() {
    const mode = this.api.mode();
    if (mode === 'detecting' || mode === 'unavailable' || !this.state.workforce().length) return;
    this.running.set(true);
    this.error.set('');
    const employees = this.state.isDemo() && mode === 'api' ? null : this.state.workforce();
    this.api.plan(employees, this.budget(), this.replacement(), this.costs(), this.minRobustness()).subscribe({
      next: r => { this.result.set(r); this.running.set(false); },
      error: e => { this.error.set(e?.error?.error ?? e?.message ?? 'Planning failed'); this.running.set(false); },
    });
  }

  setCost(id: string, v: string) {
    const n = Number(v);
    if (Number.isFinite(n) && n >= 0) this.costs.update(c => ({ ...c, [id]: n }));
  }
  costOf(a: { id: string; cost?: number }) { return this.costs()[a.id] ?? a.cost ?? 0; }

  exportCsv() {
    const p = this.plan();
    if (!p) return;
    const head = ['employee', 'department', 'job_role', 'risk_now', 'action', 'cost', 'risk_after', 'works_in_share_of_models', 'expected_net_saving'];
    const rows = p.plan.map(r => [r.employee_number ?? r.row + 1, r.department, r.job_role, r.probability, r.label, r.cost, r.new_probability, r.robustness, r.net_point]
      .map(v => `"${v}"`).join(','));
    download(`retention-plan-${this.view()}.csv`, [head.join(','), ...rows].join('\n'));
  }

  pct(v: number) { return Math.round(v * 100); }
  improvement(a: number, b: number) { return b > 0 ? `${(a / b).toFixed(1)}×` : a > b ? 'safer' : '—'; }
}
