import { Component, OnInit, inject, signal } from '@angular/core';
import { NavigationEnd, Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { filter } from 'rxjs';
import { PredictionService } from './prediction.service';
import { AppState } from './state';

type Theme = 'light' | 'dark';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  private api = inject(PredictionService);
  private router = inject(Router);
  readonly state = inject(AppState);
  readonly mode = this.api.mode;
  readonly isLocalHost = this.api.isLocalHost;
  readonly nav = [
    { path: '/', label: 'Dashboard', icon: 'M3 12l9-8 9 8M5 10v10h5v-6h4v6h5V10', exact: true },
    { path: '/employee', label: 'Employee risk check', icon: 'M12 12a4 4 0 100-8 4 4 0 000 8zm-7 9a7 7 0 0114 0', exact: false },
    { path: '/team', label: 'Team risk scan', icon: 'M9 11a3 3 0 100-6 3 3 0 000 6zm8 0a3 3 0 100-6 3 3 0 000 6zM3 20a6 6 0 0112 0m2 0a6 6 0 00-3-5.2', exact: false },
    { path: '/planner', label: 'Retention planner', icon: 'M4 19h16M7 16V9m5 7V5m5 11v-4', exact: false, badge: 'Unique' },
    { path: '/insights', label: 'Model & research', icon: 'M4 4h16v12H4zM8 20h8M12 16v4', exact: false },
  ];
  theme = signal<Theme>('light');
  menuOpen = signal(false);
  title = signal('Dashboard');

  ngOnInit() {
    let saved: Theme | null = null;
    try { saved = localStorage.getItem('theme') as Theme | null; } catch { /* storage unavailable */ }
    this.applyTheme(saved ?? (window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
    this.api.init();
    this.state.init();
    this.router.events.pipe(filter(e => e instanceof NavigationEnd)).subscribe(() => {
      this.menuOpen.set(false);
      const path = this.router.url.split('?')[0];
      this.title.set(this.nav.find(n => n.path === path)?.label ?? 'Dashboard');
    });
  }

  toggleTheme() { this.applyTheme(this.theme() === 'dark' ? 'light' : 'dark'); }
  private applyTheme(t: Theme) {
    this.theme.set(t);
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem('theme', t); } catch { /* ignore */ }
  }

  switchEngine() {
    if (this.mode() === 'api' && this.api.hasBrowserModel()) this.api.setMode('browser');
    else if (this.mode() === 'browser' && this.isLocalHost) this.api.init();
  }
}
