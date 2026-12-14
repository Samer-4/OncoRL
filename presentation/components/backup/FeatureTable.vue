<script setup lang="ts">
// Backup 5: all 43 policy inputs. Names come from data/research.json method.features (parsed from env.py and
// bayeslex/belief.py); the definitions below are keyed by name, and a missing definition fails the page.
import { METHOD } from '../../data'

const DEF: Record<string, string> = {
  time_frac: 'day ÷ 168', n_doses_frac: 'doses given ÷ 8', cum_dose_frac: 'cumulative dose ÷ 800', last_dose_frac: 'last dose ÷ 100',
  days_since_dose_frac: 'days since last dose ÷ 21', has_dosed: 'any dose given (0/1)', last_was_hold: 'last visit was a hold (0/1)',
  onc_log_T_rel: 'ln(last observed SLD ÷ baseline)', onc_log_T_trend: 'ln(last ÷ previous observed scan)', onc_has_trend: 'at least 2 observed scans',
  onc_log_T_nadir_rel: 'ln(smallest observed SLD ÷ baseline)', onc_days_since_scan_frac: 'days since last observed scan ÷ 63',
  onc_n_scans_frac: '(observed scans − 1) ÷ 2', onc_last_scan_missing: 'last scheduled scan missing', onc_log_T0: 'ln(baseline SLD ÷ 60 mm)',
  tox_anc_visit: 'visit ANC ÷ 5', tox_log_anc_rel: 'ln(visit ANC ÷ baseline ANC)', tox_below_hold: 'visit ANC < 1.5 (0/1)',
  tox_min_anc_course: 'lowest measured ANC this course ÷ 5', tox_n_below_severe_course: 'draws < 0.5 this course ÷ 3',
  tox_n_below_1_course: 'draws < 1.0 this course ÷ 3', tox_missing_frac_course: 'share of missing interim draws',
  tox_prev_course_min: 'previous course minimum ÷ 5', tox_has_prev_course: 'previous course measured (0/1)',
  tox_anc_trend: 'ln(visit ANC ÷ previous measured)', tox_n_courses_severe: 'courses with a draw < 0.5 ÷ 8', tox_log_anc0: 'ln(baseline ANC ÷ 5)',
  bel_lognadir_d25: 'E[ln next-course nadir | 25 mg/m²] ÷ 3', bel_lognadir_d50: 'same at 50 mg/m²', bel_lognadir_d75: 'same at 75 mg/m²',
  bel_lognadir_d100: 'same at 100 mg/m²', bel_sev_d25: 'E[severe days next course | 25] ÷ 7', bel_sev_d50: 'same at 50 mg/m²',
  bel_sev_d75: 'same at 75 mg/m²', bel_sev_d100: 'same at 100 mg/m²', bel_sd_lognadir_d100: 'sd of ln nadir at 100 ÷ 3',
  bel_sens_mean: 'E[first-course ln nadir at 100] ÷ 3', bel_sens_sd: 'its sd ÷ 3', bel_p_tolerant: 'P(DSN ≤ 10 under 100 every visit)',
  bel_tumour_resp: 'E[TC under 100 every visit]', bel_dsn_past_frac: 'E[accrued severe days] ÷ 10', bel_budget_left: 'E[(10 − accrued)⁺] ÷ 10',
  bel_ess_frac: 'effective distinct particles ÷ 1,000',
}
const F = METHOD.features
const COLS = [
  { h: `Treatment record (${F.shared.length})`, names: F.shared, cls: '' },
  { h: `Tumor scans (${F.oncology.length})`, names: F.oncology, cls: '' },
  { h: `Neutrophil counts (${F.toxicity.length})`, names: F.toxicity, cls: '' },
  { h: `Bayesian belief (${F.belief.length})`, names: F.belief, cls: 'bel' },
]
for (const c of COLS) for (const n of c.names) if (!DEF[n]) throw new Error(`no definition for feature ${n}`)
</script>

<template>
  <div class="bk">
    <div v-for="c in COLS" :key="c.h" class="col" :class="c.cls">
      <h3>{{ c.h }}</h3>
      <div v-for="n in c.names" :key="n" class="f"><span class="fn">{{ n }}</span><span class="fd">{{ DEF[n] }}</span></div>
    </div>
    <div class="foot">All inputs are measured-only (labs, observed scans, the clinic's own dosing record) or functions of them; nothing reads the true state. Belief features: posterior expectations over the distinct particles, computed after the visit's measurements and before the action.</div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: grid; grid-template-columns: 1fr 1.05fr 1.15fr 1.25fr; gap: 0 20px; align-content: start; }
h3 { font-size: 15px; font-weight: 700; color: var(--ink); margin: 0 0 5px; border-bottom: 3px solid var(--gray-light); padding-bottom: 3px; }
.bel h3 { color: var(--red); border-color: var(--red); }
.f { display: flex; flex-direction: column; margin-bottom: 1.5px; }
.fn { font-family: ui-monospace, Menlo, monospace; font-size: 10.5px; line-height: 1.18; color: var(--ink); }
.fd { font-size: 11.5px; line-height: 1.15; color: var(--ink2); }
.foot { grid-column: 1 / -1; font-size: 12.5px; line-height: 1.3; color: var(--ink2); margin-top: 4px; border-left: 4px solid var(--red); padding-left: 10px; }
</style>
