import { Component, computed, inject, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { evaluate } from '../engine/robust-planner';
import { AppState, ScoredEmployee, download, money, shortDept } from '../state';
import { Reveal } from '../ui/directives';

type SortKey = 'probability' | 'income' | 'years' | 'id';

@Component({
  selector: 'page-team',
  imports: [DecimalPipe, RouterLink, Reveal],
  templateUrl: './team.html',
})
export class TeamPage {
  readonly state = inject(AppState);
  private router = inject(Router);
  readonly money = money;
  readonly shortDept = shortDept;

  query = signal('');
  dept = signal('All');
  band = signal('All');
  sort = signal<SortKey>('probability');
  dir = signal<1 | -1>(-1);
  page = signal(0);
  uploadErrors = signal<string[]>([]);
  dragging = signal(false);
  readonly pageSize = 15;

  departments = computed(() => ['All', ...new Set(this.state.scored().map(e => e.department))]);

  /** Best robust action per employee (Medium/High only), from the 200-model ensemble. */
  bestAction = computed(() => {
    const m = this.state.model();
    const out = new Map<number, { label: string; robustness: number }>();
    if (!m) return out;
    const risky = this.state.scored().filter(e => e.level !== 'Low');
    const ev = evaluate(m, risky.map(e => e.data), m.robust.replacement_cost);
    ev.forEach((e, i) => {
      const opts = e.options.filter(o => o.risk_reduction > 0).sort((a, b) => b.reduction_low - a.reduction_low);
      if (opts.length) out.set(risky[i].row, { label: opts[0].label, robustness: opts[0].robustness });
    });
    return out;
  });

  filtered = computed(() => {
    const q = this.query().trim().toLowerCase();
    const list = this.state.scored().filter(e =>
      (this.dept() === 'All' || e.department === this.dept()) && (this.band() === 'All' || e.level === this.band()) &&
      (!q || e.id.toLowerCase().includes(q) || e.role.toLowerCase().includes(q)));
    const k = this.sort(), d = this.dir();
    return [...list].sort((a, b) => (k === 'id' ? a.id.localeCompare(b.id, undefined, { numeric: true }) : (a[k] as number) - (b[k] as number)) * d);
  });
  pageRows = computed(() => this.filtered().slice(this.page() * this.pageSize, (this.page() + 1) * this.pageSize));
  pages = computed(() => Math.max(1, Math.ceil(this.filtered().length / this.pageSize)));

  setSort(k: SortKey) {
    if (this.sort() === k) this.dir.set(this.dir() === 1 ? -1 : 1); else { this.sort.set(k); this.dir.set(-1); }
    this.page.set(0);
  }
  setFilter(fn: () => void) { fn(); this.page.set(0); }

  async onFile(file: File | undefined | null) {
    if (!file) return;
    const { rows, errors } = this.state.parseCsv(await file.text());
    this.uploadErrors.set(errors);
    if (rows.length && !errors.length) { this.state.uploaded.set({ name: file.name, rows }); this.page.set(0); }
  }
  drop(ev: DragEvent) { ev.preventDefault(); this.dragging.set(false); this.onFile(ev.dataTransfer?.files?.[0]); }
  useDemo() { this.state.uploaded.set(null); this.uploadErrors.set([]); this.page.set(0); }
  template() { download('retainiq-template.csv', this.state.templateCsv()); }

  exportScores() {
    const head = ['employee', 'department', 'job_role', 'risk_probability', 'risk_level', 'best_robust_action', 'action_model_agreement'];
    const rows = this.filtered().map(e => {
      const a = this.bestAction().get(e.row);
      return [e.id, e.department, e.role, e.probability.toFixed(4), e.level, a?.label ?? '', a ? a.robustness.toFixed(2) : ''].map(v => `"${v}"`).join(',');
    });
    download('retainiq-risk-scores.csv', [head.join(','), ...rows].join('\n'));
  }

  open(e: ScoredEmployee) { this.state.handoff.set(e.data); this.router.navigate(['/employee']); }
  pct(v: number) { return Math.round(v * 100); }
}
