<script setup lang="ts">
// Backup 6: the ACTUAL belief values Bayesian LexTD3 computed for the demo's default patient (P02, seed 0,
// Hansson 2010, medium noise; data/research.json demo.belief_example, the same numbers as the demo's belief panel).
import { C } from '../../theme/tokens'
import { linear } from '../../utils/geom'
import { DEMO, TRAIN, int } from '../../data'

const EX = DEMO.belief_example
const SHOWN = EX.shown_days.map((d: number) => EX.visits.find((v: any) => Math.abs(v.day - d) < 1e-9))
const TEXT = ['before treatment', 'after 1 course of blood tests', 'after 3 courses and the first scan']
const BX = linear(0, 106, 30, 330)
const BY = linear(0, 6.5, 176, 44)
const pText = (p: number) => (p * 100 < 0.5 ? '<1%' : `${Math.round(p * 100)}%`)
const P02 = DEMO.patients.P02
</script>

<template>
  <div class="b6">
    <div class="sub">Demo patient {{ EX.patient }} · Bayesian LexTD3 · seed {{ EX.seed }} · Hansson 2010 · noisy labs. Each visit uses only the measurements available at that visit ({{ SHOWN.length }} of {{ EX.visits.length }} visits shown).</div>
    <div class="cols">
      <div v-for="(v, k) in SHOWN" :key="k" class="col">
        <div class="day">Day {{ v.day }} <span>{{ TEXT[k] }}</span></div>
        <div class="p"><b class="num">{{ pText(v.p_tolerant) }}</b> estimated chance of staying within the 10-day budget at 100 mg/m² every visit</div>
        <svg viewBox="0 0 360 214" width="360" height="214">
          <text x="30" y="16" font-size="14" font-weight="700" class="t-ink">Predicted severe days, next course</text>
          <line :x1="BX(10)" :x2="BX(106)" :y1="BY(0)" :y2="BY(0)" :stroke="C.ink2" stroke-width="1.5" />
          <g v-for="(d, i) in v.ref_doses" :key="d">
            <rect :x="BX(d) - 20" :y="BY(v.severe_ref[i])" width="40" :height="Math.max(1, BY(0) - BY(v.severe_ref[i]))" rx="3" :fill="C.gray" />
            <text :x="BX(d)" :y="BY(v.severe_ref[i]) - 6" text-anchor="middle" font-size="14" class="t-ink num">{{ v.severe_ref[i].toFixed(1) }}</text>
            <text :x="BX(d)" :y="BY(0) + 18" text-anchor="middle" font-size="13">{{ d }}</text>
          </g>
          <text :x="BX(106)" :y="BY(0) + 36" text-anchor="end" font-size="13">reference dose, mg/m²</text>
          <line :x1="BX(v.dose)" :x2="BX(v.dose)" :y1="BY(0)" :y2="30" :stroke="C.red" stroke-width="3" />
          <text :x="BX(v.dose) + (v.dose > 60 ? -6 : 6)" y="44" :text-anchor="v.dose > 60 ? 'end' : 'start'" font-size="14" font-weight="700" :fill="C.redDark" class="halo">dose given: {{ Math.round(v.dose) }}</text>
        </svg>
      </div>
    </div>
    <div class="foot">
      In the simulation, P02 really is susceptible: {{ P02.ref_dsn_days }} severe days on a fixed full-dose schedule. Probabilities, not certainty; the true parameters stay hidden.
      The belief is a particle filter over a prior of {{ int(TRAIN.prior_particles) }} profiles ({{ TRAIN.prior_patients }} training patients × {{ TRAIN.anc_models }} neutrophil models), updated from measured blood counts, scans and executed doses only.
    </div>
  </div>
</template>

<style scoped>
.b6 { position: absolute; inset: 0 56px; color: var(--ink2); }
.sub { font-size: 16px; }
.cols { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-top: 14px; }
.col { border: 2px solid var(--gray-light); border-radius: 16px; padding: 14px 16px 0; }
.day { font-size: 21px; font-weight: 700; color: var(--ink); }
.day span { font-size: 14px; font-weight: 400; color: var(--ink2); margin-left: 6px; }
.p { font-size: 14.5px; line-height: 1.3; margin-top: 6px; }
.p b { display: block; font-size: 44px; line-height: 1.05; color: var(--red); }
.col svg { display: block; margin: 8px 0 0 -16px; }
.foot { font-size: 14.5px; line-height: 1.4; margin-top: 12px; }
</style>
