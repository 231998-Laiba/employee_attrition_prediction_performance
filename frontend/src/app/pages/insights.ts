import { Component, computed, inject, signal } from '@angular/core';
import { DecimalPipe, KeyValuePipe } from '@angular/common';
import { AppState, money } from '../state';
import { ResearchSection } from '../sections/research';
import { NoveltySection } from '../sections/novelty';
import { Reveal } from '../ui/directives';

type Tab = 'results' | 'novelty' | 'decisions' | 'method';

@Component({
  selector: 'page-insights',
  imports: [DecimalPipe, KeyValuePipe, ResearchSection, NoveltySection, Reveal],
  templateUrl: './insights.html',
})
export class InsightsPage {
  readonly state = inject(AppState);
  readonly money = money;
  tab = signal<Tab>('results');
  readonly tabs: { id: Tab; label: string }[] = [
    { id: 'results', label: 'Results vs the paper' }, { id: 'novelty', label: 'Novelty & prior work' },
    { id: 'decisions', label: 'Cost & risk analysis' }, { id: 'method', label: 'Method & model card' },
  ];
  protocols = computed(() => {
    const p = this.state.report()?.paper_protocol;
    return p ? Object.entries(p.protocols).map(([name, v]) => ({ name, ...v, closest: name === p.closest })) : [];
  });
  champ = computed(() => { const r = this.state.report(); return r ? r.models[r.champion] : null; });
  pct(v: number, d = 1) { return (v * 100).toFixed(d) + '%'; }
}
