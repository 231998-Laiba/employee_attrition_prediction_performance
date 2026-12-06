import { Component, computed, inject } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { AppState, ScoredEmployee, money, shortDept } from '../state';
import { BarList, BarItem } from '../ui/charts';
import { CountUp, Reveal } from '../ui/directives';

@Component({
  selector: 'page-dashboard',
  imports: [DecimalPipe, RouterLink, BarList, CountUp, Reveal],
  templateUrl: './dashboard.html',
})
export class DashboardPage {
  readonly state = inject(AppState);
  private router = inject(Router);
  readonly money = money;
  readonly shortDept = shortDept;

  watchlist = computed(() => [...this.state.scored()].sort((a, b) => b.probability - a.probability).slice(0, 8));

  departments = computed(() => {
    const groups = new Map<string, ScoredEmployee[]>();
    for (const e of this.state.scored()) groups.set(e.department, [...(groups.get(e.department) ?? []), e]);
    return [...groups.entries()].map(([d, list]) => {
      const n = list.length, c = (l: string) => list.filter(e => e.level === l).length;
      return {
        name: shortDept(d), n, high: c('High'), medium: c('Medium'), low: c('Low'),
        mean: list.reduce((s, e) => s + e.probability, 0) / n,
      };
    }).sort((a, b) => b.mean - a.mean);
  });

  drivers = computed<BarItem[]>(() => (this.state.report()?.top_features ?? []).slice(0, 7).map(f => ({
    label: f.label, value: f.importance, display: `${Math.round(f.importance * 100)}%`,
  })));

  hotspots = computed<BarItem[]>(() => {
    const r = this.state.report();
    if (!r) return [];
    const pick = (key: string, value: string | number, label: string): BarItem | null => {
      const row = r.eda[key]?.find(x => String(x.value) === String(value));
      return row ? { label, value: row.rate, display: `${(row.rate * 100).toFixed(0)}%`, note: `${row.left} of ${row.n} left`, color: 'var(--bad)' } : null;
    };
    return [
      pick('OverTime', 'Yes', 'Works overtime'), pick('MaritalStatus', 'Single', 'Single'),
      pick('BusinessTravel', 'Travel_Frequently', 'Travels frequently'), pick('JobLevel', 1, 'Entry level (job level 1)'),
      pick('Age_Category', 'Young', 'Under 30'), pick('WorkLifeBalance', 1, 'Poor work-life balance'),
    ].filter((x): x is BarItem => !!x).sort((a, b) => b.value - a.value);
  });

  nestedAcc = computed(() => { const r = this.state.report(); return r ? (r.nested_cv[r.champion] ?? Object.values(r.nested_cv)[0])['accuracy'].mean : 0; });
  plan = computed(() => this.state.report()?.novelty.default_plan ?? null);

  open(e: ScoredEmployee) {
    this.state.handoff.set(e.data);
    this.router.navigate(['/employee']);
  }
  pct(v: number) { return Math.round(v * 100); }
}
