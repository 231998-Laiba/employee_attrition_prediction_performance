import { Injectable, computed, inject, signal } from '@angular/core';
import { ModelReport, PredictionService } from './prediction.service';
import type { BrowserModel, Raw } from './engine/browser-model';
import { predictProba, riskLevel, withDefaults } from './engine/browser-model';
import { FEATURES } from './feature-schema';

export interface ScoredEmployee {
  row: number; id: string; data: Raw; probability: number; level: 'Low' | 'Medium' | 'High';
  department: string; role: string; overtime: string; income: number; years: number;
}

/** App-wide state: model report, the active workforce (demo or uploaded CSV) and its risk scores. */
@Injectable({ providedIn: 'root' })
export class AppState {
  private api = inject(PredictionService);
  readonly report = signal<ModelReport | null>(null);
  readonly reportError = signal(false);
  readonly model = signal<BrowserModel | null>(null);
  readonly uploaded = signal<{ name: string; rows: Raw[] } | null>(null);
  /** Employee handed from another page to the risk check (e.g. "Open" in the team list). */
  readonly handoff = signal<Raw | null>(null);

  readonly workforce = computed<Raw[]>(() => this.uploaded()?.rows ?? this.model()?.cohort ?? []);
  readonly workforceName = computed(() => this.uploaded()?.name ?? 'Demo workforce (294 held-out IBM employees)');
  readonly isDemo = computed(() => !this.uploaded());

  readonly scored = computed<ScoredEmployee[]>(() => {
    const m = this.model();
    if (!m) return [];
    return this.workforce().map((raw, row) => {
      const x = withDefaults(m, raw);
      const p = predictProba(m, x);
      return {
        row, id: x['EmployeeNumber'] ? String(x['EmployeeNumber']) : `#${row + 1}`, data: x, probability: p, level: riskLevel(m, p),
        department: String(x['Department']), role: String(x['JobRole']), overtime: String(x['OverTime']),
        income: Number(x['MonthlyIncome']), years: Number(x['YearsAtCompany']),
      };
    });
  });

  readonly summary = computed(() => {
    const s = this.scored();
    const n = s.length || 1;
    const by = (l: string) => s.filter(e => e.level === l).length;
    const expected = s.reduce((a, e) => a + e.probability, 0);
    const replacement = this.model()?.robust.replacement_cost ?? 15000;
    return {
      n: s.length, high: by('High'), medium: by('Medium'), low: by('Low'),
      expectedLeavers: expected, expectedRate: expected / n, exposure: expected * replacement,
    };
  });

  async init() {
    this.api.report().subscribe({ next: r => this.report.set(r), error: () => this.reportError.set(true) });
    try { this.model.set(await this.api.model$()); } catch { /* engine card shows the error */ }
  }

  /** Parse an uploaded CSV with the IBM HR column names (Attrition, if present, is ignored). */
  parseCsv(text: string): { rows: Raw[]; errors: string[] } {
    const lines = text.replace(/\r/g, '').split('\n').filter(l => l.trim());
    if (lines.length < 2) return { rows: [], errors: ['The file needs a header row and at least one employee.'] };
    const split = (l: string) => {
      const out: string[] = []; let cur = '', q = false;
      for (const ch of l) {
        if (ch === '"') q = !q; else if (ch === ',' && !q) { out.push(cur); cur = ''; } else cur += ch;
      }
      out.push(cur);
      return out.map(v => v.trim());
    };
    const header = split(lines[0]);
    const required = FEATURES.filter(f => f.required).map(f => f.name);
    const missing = required.filter(c => !header.includes(c));
    if (missing.length) return { rows: [], errors: [`Missing columns: ${missing.join(', ')}`] };
    const rows: Raw[] = [], errors: string[] = [];
    lines.slice(1, 2001).forEach((line, i) => {
      const cells = split(line);
      const row: Raw = {};
      for (const f of FEATURES) {
        const j = header.indexOf(f.name);
        if (j < 0) continue;
        const v = cells[j];
        row[f.name] = f.kind === 'category' ? v : Number(v);
        if (f.kind !== 'category' && !Number.isFinite(row[f.name] as number)) errors.push(`Row ${i + 2}: ${f.name} is not a number`);
      }
      rows.push(row);
    });
    return { rows, errors: errors.slice(0, 8) };
  }

  templateCsv(): string {
    const cols = FEATURES.map(f => f.name);
    const rows = (this.model()?.cohort ?? []).slice(0, 5).map(r => cols.map(c => r[c] ?? '').join(','));
    return [cols.join(','), ...rows].join('\n');
  }
}

export function download(name: string, text: string, type = 'text/csv') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const money = (v: number) => {
  const a = Math.abs(v), s = v < 0 ? '−$' : '$';
  return a >= 1e6 ? `${s}${(a / 1e6).toFixed(2)}M` : a >= 1e3 ? `${s}${(a / 1e3).toFixed(a >= 1e5 ? 0 : 1)}k` : `${s}${Math.round(a)}`;
};
export const shortDept = (d: string) => d.replace('Research & Development', 'R&D').replace('Human Resources', 'HR');
