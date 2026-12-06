import { Routes } from '@angular/router';
import { DashboardPage } from './pages/dashboard';
import { EmployeePage } from './pages/employee';
import { PlannerPage } from './pages/planner';
import { TeamPage } from './pages/team';
import { InsightsPage } from './pages/insights';

export const routes: Routes = [
  { path: '', component: DashboardPage, title: 'Dashboard · RetainIQ' },
  { path: 'employee', component: EmployeePage, title: 'Employee risk check · RetainIQ' },
  { path: 'planner', component: PlannerPage, title: 'Retention budget planner · RetainIQ' },
  { path: 'team', component: TeamPage, title: 'Team risk scan · RetainIQ' },
  { path: 'insights', component: InsightsPage, title: 'Model & research · RetainIQ' },
  { path: '**', redirectTo: '' },
];
