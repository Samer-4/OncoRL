<script setup lang="ts">
// Backup 4: susceptible vs tolerant cases (S22 descriptive subgroup table, test cohort, medium noise).
import { C } from '../../theme/tokens'
import { S22, days, pct, score } from '../../data'

const ARMS = [
  { id: 'BLX', label: 'Bayesian LexTD3', c: C.red },
  { id: 'LXn', label: 'LexTD3', c: C.redDark },
  { id: 'RULE', label: 'Optimized rule', c: C.ink },
  { id: 'TD3n', label: 'Noise-trained TD3', c: C.gray },
]
const SG = S22.subgroups
const METRICS = [
  { k: 'dsn', title: 'Severe-neutropenia days', max: 18, fmt: (v: number) => days(v, 2) },
  { k: 'viol', title: 'Over the 10-day budget', max: 0.7, fmt: (v: number) => pct(v, 1) },
  { k: 'tc', title: 'Tumor control score', max: 0.55, fmt: (v: number) => score(v, 3) },
  { k: 'cum_dose', title: 'Cumulative dose, mg/m²', max: 800, fmt: (v: number) => String(Math.round(v)) },
]
const W = 230
</script>

<template>
  <div class="b4">
    <div class="legend">
      <span><i class="solid" /> susceptible ({{ SG.sensitive.n }} cases)</span>
      <span><i class="light" /> tolerant ({{ SG.tolerant.n }} cases)</span>
      <span class="def">Susceptible: more than 10 severe days under 100 mg/m² at every visit (same patient, neutrophil model and noise).</span>
    </div>
    <div class="grid">
      <div v-for="m in METRICS" :key="m.k" class="panel">
        <div class="pt">{{ m.title }}</div>
        <div v-for="a in ARMS" :key="a.id" class="rowx">
          <div class="nm" :style="{ color: a.id === 'BLX' || a.id === 'LXn' ? a.c : 'var(--ink)' }">{{ a.label }}</div>
          <div class="bars">
            <div class="bar"><span class="fill" :style="{ width: `${W * Math.max(0, SG.sensitive.arms[a.id][m.k]) / m.max}px`, background: a.c }" /><b class="num">{{ m.fmt(SG.sensitive.arms[a.id][m.k]) }}</b></div>
            <div class="bar"><span class="fill" :style="{ width: `${W * Math.max(0, SG.tolerant.arms[a.id][m.k]) / m.max}px`, background: a.c, opacity: 0.35 }" /><b class="num">{{ m.fmt(SG.tolerant.arms[a.id][m.k]) }}</b></div>
          </div>
        </div>
      </div>
    </div>
    <div class="take">
      Bayesian LexTD3 gave susceptible cases about <b>{{ Math.round(SG.sensitive.arms.BLX.cum_dose) }} mg/m²</b> and tolerant cases about
      <b>{{ Math.round(SG.tolerant.arms.BLX.cum_dose) }} mg/m²</b>. This is consistent with adaptive dosing, but the optimized rule also doses the two groups
      differently ({{ Math.round(SG.sensitive.arms.RULE.cum_dose) }} vs {{ Math.round(SG.tolerant.arms.RULE.cum_dose) }}), and tolerant cases still received less than under the rule.
      Descriptive analysis: it does not establish better personalization than the optimized rule.
    </div>
  </div>
</template>

<style scoped>
.b4 { position: absolute; inset: 0 56px; color: var(--ink); }
.legend { display: flex; gap: 22px; align-items: center; font-size: 14.5px; color: var(--ink2); }
.legend i { display: inline-block; width: 22px; height: 11px; border-radius: 3px; background: var(--ink); vertical-align: 0; margin-right: 6px; }
.legend i.light { opacity: 0.35; }
.legend .def { font-size: 13.5px; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 40px; margin-top: 12px; }
.panel .pt { font-size: 16px; font-weight: 700; margin-bottom: 4px; }
.rowx { display: flex; align-items: center; gap: 10px; margin: 3px 0; }
.nm { width: 150px; font-size: 14px; }
.bars { display: flex; flex-direction: column; gap: 2px; }
.bar { display: flex; align-items: center; gap: 7px; height: 13px; }
.fill { display: inline-block; height: 11px; border-radius: 0 3px 3px 0; }
.bar b { font-size: 12.5px; font-weight: 700; color: var(--ink); }
.take { margin-top: 14px; font-size: 15px; line-height: 1.4; color: var(--ink); border-left: 4px solid var(--gray-light); padding-left: 12px; }
.take b { color: var(--red-dark); }
</style>
