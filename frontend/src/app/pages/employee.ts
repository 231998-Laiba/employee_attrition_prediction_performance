import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { DecimalPipe } from '@angular/common';
import { RouterLink } from '@angular/router';
import { FEATURES, SAMPLES, Feature } from '../feature-schema';
import { PredictionResponse, PredictionService, Recommendation } from '../prediction.service';
import { engineer } from '../engine/browser-model';
import { AppState, money } from '../state';
import { Gauge } from '../ui/charts';
import { Reveal } from '../ui/directives';

type Values = Record<string, string | number | null>;
const defaults = (): Values => Object.fromEntries(FEATURES.map(f => [f.name, f.default ?? null]));
const GROUP_ICONS: Record<string, string> = {
  Profile: '👤', 'Role and career': '💼', Compensation: '💰', 'Work environment': '🏢',
  'Satisfaction and performance': '⭐', 'Employee record': '🗂️',
};
const ORDER = ['Profile', 'Role and career', 'Compensation', 'Work environment', 'Satisfaction and performance', 'Employee record'];
const ENGINEERED = [
  ['Education_EducationField', 'Education × field'], ['Avg_Age_in_Department', 'Avg age in department'],
  ['Age_Category', 'Age category'], ['Tenure_Ratio', 'Tenure ratio'], ['Experience_Per_Year', 'Experience per year of age'],
  ['Salary_Category', 'Salary category'], ['HourlyRate_Efficiency', 'Hourly-rate efficiency'],
];

@Component({
  selector: 'page-employee',
  imports: [DecimalPipe, RouterLink, Gauge, Reveal],
  templateUrl: './employee.html',
})
export class EmployeePage implements OnInit {
  private api = inject(PredictionService);
  readonly state = inject(AppState);
  readonly money = money;
  readonly fields = FEATURES;
  readonly inputCount = FEATURES.length;           // 34 inputs + Attrition (the predicted column) = 35
  readonly usedCount = FEATURES.filter(f => !f.removed).length;
  readonly groups = ORDER.filter(g => FEATURES.some(f => f.group === g)).map(name => ({
    name, icon: GROUP_ICONS[name] ?? '•', fields: FEATURES.filter(f => f.group === name),
  }));
  readonly labels = Object.fromEntries(FEATURES.map(f => [f.name, f.label]));
  readonly mode = this.api.mode;

  activeGroup = signal(this.groups[0].name);
  values = signal<Values>(defaults());
  loading = signal(false);
  error = signal('');
  result = signal<PredictionResponse | null>(null);
  previous = signal<number | null>(null);
  applied = signal<string[]>([]);
  search = signal('');

  filled = computed(() => this.fields.filter(f => this.isFilled(f.name)).length);
  groupFilled = (g: { fields: Feature[] }) => g.fields.filter(f => this.isFilled(f.name)).length;
  maxImpact = computed(() => Math.max(0.01, ...(this.result()?.drivers ?? []).map(d => Math.abs(d.impact))));
  low = computed(() => this.state.report()?.risk_bands.low ?? 0.35);
  high = computed(() => this.state.report()?.risk_bands.high ?? 0.6);
  threshold = computed(() => this.state.report()?.cost.optimal_threshold ?? 0.5);
  models = computed(() => this.state.model()?.robust.weights.length ?? 200);
  matches = computed(() => {
    const q = this.search().trim().toLowerCase();
    const list = this.state.scored();
    return (q ? list.filter(e => e.id.toLowerCase().includes(q) || e.role.toLowerCase().includes(q)) : list).slice(0, 6);
  });
  derived = computed(() => {
    const m = this.state.model(), r = this.result();
    if (!m || !r) return [];
    const x = engineer(m, this.payload() ?? {});
    return ENGINEERED.map(([k, label]) => ({ label, value: typeof x[k] === 'number' ? (x[k] as number).toFixed(2) : String(x[k]) }));
  });

  ngOnInit() {
    const h = this.state.handoff();
    if (h) { this.state.handoff.set(null); this.loadRow(h); }
  }

  private isFilled(name: string) { const v = this.values()[name]; return v !== null && v !== ''; }

  set(field: Feature, raw: string) {
    let v: string | number | null = raw === '' ? null : raw;
    if (v !== null && (field.kind === 'number' || field.kind === 'ordinal')) v = Number(raw);
    this.values.update(cur => ({ ...cur, [field.name]: v }));
  }
  isSelected(field: Feature, value: string | number) { return String(this.values()[field.name]) === String(value); }

  loadRow(row: Record<string, string | number>) {
    this.values.set({ ...defaults(), ...row });
    this.error.set(''); this.applied.set([]); this.previous.set(null); this.search.set('');
    this.submit();
  }
  load(sample: string) { this.loadRow(SAMPLES[sample]); }
  clear() { this.values.set(defaults()); this.result.set(null); this.error.set(''); this.applied.set([]); this.previous.set(null); }

  apply(r: Recommendation) {
    this.previous.set(this.result()?.probability_leave ?? null);
    this.values.update(cur => ({ ...cur, [r.feature]: r.suggested_value }));
    this.applied.update(a => [...a, r.label]);
    this.submit(true);
  }

  private payload(): Record<string, string | number> | null {
    const out: Record<string, string | number> = {};
    for (const f of this.fields) {
      const v = this.values()[f.name];
      if (v === null || v === '') return null;
      out[f.name] = f.kind === 'number' ? Number(v) : (v as string | number);
    }
    return out;
  }

  submit(keepPrevious = false) {
    this.error.set('');
    if (!keepPrevious) this.previous.set(null);
    for (const f of this.fields) {
      const v = this.values()[f.name];
      if (v === null || v === '') {
        this.activeGroup.set(f.group);
        this.error.set(`Please fill in "${f.label}" (${f.group}).`);
        return;
      }
      if (f.kind === 'number') {
        const n = Number(v);
        if (!Number.isFinite(n) || (f.min !== undefined && n < f.min) || (f.max !== undefined && n > f.max)) {
          this.activeGroup.set(f.group);
          this.error.set(`"${f.label}" must be a number between ${f.min} and ${f.max}.`);
          return;
        }
      }
    }
    this.loading.set(true);
    this.api.predict(this.payload()!).subscribe({
      next: r => { this.result.set(r); this.loading.set(false); },
      error: err => {
        const body = err?.error;
        const detail = body?.details?.join('; ') || body?.error || err?.message;
        this.error.set(err?.status === 0 || err?.status === 502 || err?.status === 504
          ? 'Cannot reach the Flask API. Start it with: python backend/app.py, or switch to the in-browser engine (top right).'
          : err?.status ? `API error ${err.status}: ${detail}` : `Prediction failed: ${detail}`);
        this.loading.set(false);
      },
    });
  }

  pct(x: number) { return Math.round(x * 100); }
  advice(level: string) {
    return level === 'High'
      ? 'Schedule a supportive stay conversation this week. Start with workload, overtime and career path.'
      : level === 'Medium'
        ? 'Worth a check-in at the next 1:1. Several factors point toward risk but none is decisive.'
        : 'Profile resembles employees who stay. Keep the normal review rhythm.';
  }
}
