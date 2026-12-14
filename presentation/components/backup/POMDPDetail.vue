<script setup lang="ts">
// Backup 4: the exact decision problem (src/oncorl/v2rl/env.py, config.py, noise.py; configs/v2rl/pilot.yaml),
// every constant from data/research.json method.
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { METHOD, TRAIN } from '../../data'

const E = METHOD.env
const N = METHOD.noise_medium
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html' })
const ROWS = [
  { k: 'Hidden state sₜ', v: 'PK amounts A₁, A₂, A₃ and the tumor exposure A; neutrophil chain Prol, Tr₁₋₃, Circ; lesion diameters LDⱼ; resistance clock τ; accrued severe time. Patient parameters θ (PK, tumor, one of four neutrophil models) are drawn once per episode and never observed.' },
  { k: 'Action', v: `requested dose a ∈ [0, ${E.max_dose}] mg/m², continuous. Actor output u ∈ [−1, 1], a = ${E.max_dose / 2}(u + 1).`, eq: '' },
  { k: 'Protocol (in the environment)', v: `administered d = 0 if the measured pre-dose ANC < ${E.anc_hold_threshold} × 10⁹/L or a < ${E.min_administered_dose} mg/m²; otherwise d = a. Critics are trained on the requested a.` },
  { k: 'Transition', v: `deterministic pharmacology at 6-hour steps for Δt = ${E.cycle_days} days if d > 0, ${E.hold_days} days if d = 0; the last decision is before day ${E.horizon_days}, and the final transition runs untreated to day ${E.evaluation_day} (fixed outcome day, no early termination).` },
  { k: 'Observation oₜ', v: `measured ANC at every visit (never missing) and on days ${E.lab_days_after_visit.join(' and ')} of a course; scans on days 0, 63, 126, ${E.evaluation_day}. Medium noise: log-normal sd ${N.anc_log_sd} (ANC), ${N.scan_log_sd} (scans); ${Math.round(100 * N.p_lab_missing)}% of interim labs and ${Math.round(100 * N.p_scan_missing)}% of scans missing. Policy input: ${TRAIN.base_features} features (+${TRAIN.belief_features} belief features).` },
  { k: 'Signals (true state, training only)', eq: tex(String.raw`r^T_t = -\big(\ln \mathrm{SLD}(t_{k+1}) - \ln \mathrm{SLD}(t_k)\big),\quad c_t = \tfrac{1}{${E.cost_unit_days}}\textstyle\int_{t_k}^{t_{k+1}} \mathbb 1[\mathrm{ANC}(t) < ${E.severe_anc}]\,dt,\quad \gamma = ${E.gamma_per_cycle}`), v: 'Σ rᵀ telescopes to the tumor-control score; 7·Σ c is the patient\'s severe-neutropenia days.' },
  { k: 'Objectives', v: `standard TD3: maximize E[Σ rᵀ − λc], λ adapted so E[DSN] ≤ ${E.kappa_days} days (one pooled multiplier). Lexicographic TD3: per-state priority with a patient budget B = ${METHOD.lex.budget_days} days (slide 12).` },
  { k: 'Initial state', v: `patient drawn from the training cohort (${TRAIN.training_patients.toLocaleString('en-US')} patients), neutrophil model uniform over ${E.anc_sets.length}, training noise level uniform over clean, low, medium, high.` },
]
</script>

<template>
  <div class="bk">
    <div v-for="r in ROWS" :key="r.k" class="row">
      <div class="k">{{ r.k }}</div>
      <div class="v"><div v-if="r.eq" class="eq" v-html="r.eq" />{{ r.v }}</div>
    </div>
  </div>
</template>

<style scoped>
.bk { position: absolute; inset: 0 56px; display: flex; flex-direction: column; gap: 7px; }
.row { display: grid; grid-template-columns: 230px 1fr; gap: 18px; border-bottom: 1px solid var(--grid); padding-bottom: 6px; }
.k { font-size: 15.5px; font-weight: 700; color: var(--ink); }
.v { font-size: 14.5px; line-height: 1.35; color: var(--ink2); }
.eq { font-size: 16px; color: var(--ink); margin-bottom: 2px; }
</style>
