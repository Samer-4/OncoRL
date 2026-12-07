<script setup lang="ts">
// Backup 3: full S22 results with 95% intervals, the rule frontier, and the matched-toxicity contrasts
// (confirmatory: Bonferroni m = 4, both adjusted intervals must exclude 0; secondary: unadjusted 95%).
import { C, markerPath } from '../../theme/tokens'
import type { Marker } from '../../theme/tokens'
import { linear } from '../../utils/geom'
import { clipPolyline, ticks } from '../../utils/chart'
import { ARM_ORDER_22, S22, days, pct, score, signed } from '../../data'

const P = { x0: 70, x1: 560, y0: 318, y1: 24 }
const X = linear(0, 12, P.x0, P.x1)
const Y = linear(0, 0.5, P.y0, P.y1)
const STYLE: Record<string, { m: Marker; c: string }> = {
  RULE: { m: 'square', c: C.ink }, TD3c: { m: 'triangleDown', c: C.gray }, TD3n: { m: 'triangle', c: C.gray },
  BTD3: { m: 'circle', c: C.gray }, LXn: { m: 'diamond', c: C.redDark }, BLX: { m: 'circle', c: C.red },
}
const frontier = clipPolyline(S22.frontier.map((p: any) => ({ x: p.dsn, y: p.tc })), 0, 12, 0, 0.5)
  .map(run => run.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(''))

// forest
const ROWS = [
  { id: 'BLX-LXn', name: 'H1 Bayesian LexTD3 − LexTD3' },
  { id: 'BLX-BTD3', name: 'H2 Bayesian LexTD3 − Bayesian TD3' },
  { id: 'BTD3-TD3n', name: 'H3 Bayesian TD3 − noise-trained TD3' },
  { id: 'BLX-RULE', name: 'H4 Bayesian LexTD3 − optimized rule' },
  { id: 'BLX-TD3n', name: 'Bayesian LexTD3 − noise-trained TD3' },
  { id: 'LXn-TD3n', name: 'LexTD3 − noise-trained TD3' },
  { id: 'BLX-TD3c', name: 'Bayesian LexTD3 − clean-trained TD3' },
  { id: 'LXn-RULE', name: 'LexTD3 − optimized rule' },
  { id: 'TD3n-RULE', name: 'Noise-trained TD3 − optimized rule' },
].map((r) => {
  const c = S22.contrasts.find((x: any) => x.id === r.id)
  const conf = c.family === 'confirmatory'
  return { ...r, c, conf, lo: conf ? c.lo_adj : c.lo95, hi: conf ? c.hi_adj : c.hi95, tlo: conf ? c.t_lo_adj : c.t_lo95, thi: conf ? c.t_hi_adj : c.t_hi95 }
})
const F = { x0: 862, x1: 1100 }
const FX = linear(-0.2, 0.25, F.x0, F.x1)
const rowY = (i: number) => 52 + i * 34 + (i >= 4 ? 30 : 0)
</script>

<template>
  <div class="b3">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- scatter with 95% intervals and the frontier -->
      <g class="plot-ci" :data-x0="0" :data-x1="12" :data-px0="P.x0" :data-px1="P.x1" :data-y0="0" :data-y1="0.5" :data-py0="P.y0" :data-py1="P.y1">
        <line v-for="t in ticks(0, 0.5, 0.1)" :key="`y${t}`" :x1="P.x0" :x2="P.x1" :y1="Y(t)" :y2="Y(t)" :stroke="C.grid" stroke-width="1.2" />
        <text v-for="t in ticks(0, 0.5, 0.1)" :key="`ty${t}`" :x="P.x0 - 8" :y="Y(t) + 4" text-anchor="end" font-size="12.5">{{ t.toFixed(1) }}</text>
        <text v-for="t in ticks(0, 12, 2)" :key="`tx${t}`" :x="X(t)" :y="P.y0 + 17" text-anchor="middle" font-size="12.5">{{ t }}</text>
        <line :x1="P.x0" :x2="P.x1" :y1="P.y0" :y2="P.y0" :stroke="C.ink2" stroke-width="1.2" />
        <line :x1="P.x0" :x2="P.x0" :y1="P.y0" :y2="P.y1" :stroke="C.ink2" stroke-width="1.2" />
        <text :x="(P.x0 + P.x1) / 2" :y="P.y0 + 36" text-anchor="middle" font-size="13.5" class="t-ink">Severe-neutropenia days per patient (95% CI)</text>
        <text x="20" :y="(P.y0 + P.y1) / 2" text-anchor="middle" font-size="13.5" class="t-ink" :transform="`rotate(-90 20 ${(P.y0 + P.y1) / 2})`">Tumor control score (95% CI)</text>
        <path v-for="(d, i) in frontier" :key="`f${i}`" :d="d" fill="none" :stroke="C.gray" stroke-width="2" stroke-dasharray="5 4" />
        <text :x="X(10.6)" :y="Y(0.46)" text-anchor="middle" font-size="12" :fill="C.ink2">rule frontier</text>
        <g v-for="id in ARM_ORDER_22" :key="id" class="pt-ci" :data-arm="id" :data-dsn="S22.arms[id].dsn" :data-tc="S22.arms[id].tc">
          <line :x1="X(S22.arms[id].dsn_lo)" :x2="X(S22.arms[id].dsn_hi)" :y1="Y(S22.arms[id].tc)" :y2="Y(S22.arms[id].tc)" :stroke="STYLE[id].c" stroke-width="2" />
          <line :x1="X(S22.arms[id].dsn)" :x2="X(S22.arms[id].dsn)" :y1="Y(S22.arms[id].tc_lo)" :y2="Y(S22.arms[id].tc_hi)" :stroke="STYLE[id].c" stroke-width="2" opacity="0.45" />
          <path class="mark" :d="markerPath(STYLE[id].m, 7)" :transform="`translate(${X(S22.arms[id].dsn)},${Y(S22.arms[id].tc)})`" :fill="STYLE[id].c" stroke="#fff" stroke-width="2" />
        </g>
      </g>

      <!-- forest of matched-toxicity contrasts -->
      <text x="620" y="20" font-size="15" font-weight="700" class="t-ink">Matched-toxicity tumor control (difference from the rule frontier at equal toxicity)</text>
      <rect :x="FX(-0.05)" y="34" :width="FX(0.05) - FX(-0.05)" :height="rowY(8) - 14" :fill="C.grid" />
      <line :x1="FX(0)" :x2="FX(0)" y1="34" :y2="rowY(8) + 20" :stroke="C.ink2" stroke-width="1.2" />
      <text v-for="t in [-0.2, -0.1, 0, 0.1, 0.2]" :key="`f${t}`" :x="FX(t)" :y="rowY(8) + 36" text-anchor="middle" font-size="12">{{ t === 0 ? '0' : signed(t, 1) }}</text>
      <text x="620" y="44" font-size="12.5" font-weight="700" :fill="C.red">CONFIRMATORY · Bonferroni m = 4 · bootstrap (thick) and seed-level (thin) adjusted intervals</text>
      <text x="620" :y="rowY(4) - 22" font-size="12.5" font-weight="700" :fill="C.ink2">SECONDARY · unadjusted 95% intervals</text>
      <g v-for="(r, i) in ROWS" :key="r.id" :transform="`translate(0,${rowY(i)})`">
        <text x="620" y="16" font-size="13.5" class="t-ink">{{ r.name }}</text>
        <line :x1="FX(Math.max(-0.2, r.tlo))" :x2="FX(Math.min(0.25, r.thi))" y1="11" y2="11" :stroke="C.ink2" stroke-width="1.5" />
        <line :x1="FX(Math.max(-0.2, r.lo))" :x2="FX(Math.min(0.25, r.hi))" y1="11" y2="11" :stroke="r.conf ? C.red : C.ink" stroke-width="5" stroke-linecap="round" />
        <circle :cx="FX(r.c.point)" cy="11" r="5" fill="#fff" :stroke="r.conf ? C.red : C.ink" stroke-width="2.5" />
        <text :x="F.x1 + 8" y="16" font-size="12.5" class="t-ink">{{ signed(r.c.point) }}</text>
        <text :x="F.x1 + 54" y="16" font-size="12.5" :font-weight="r.c.decision === 'superior' || r.c.decision === 'equivalent' ? 700 : 400"
              :fill="r.c.decision === 'inconclusive' ? C.ink2 : C.ink">{{ r.c.decision }}</text>
      </g>
      <text :x="FX(0.0)" :y="rowY(8) + 52" text-anchor="middle" font-size="12" :fill="C.ink2">shaded: equivalence margin ±0.05</text>
    </svg>

    <table class="tbl">
      <thead><tr><th>Strategy</th><th>Tumor control [95% CI]</th><th>Severe days [95% CI]</th><th>Over budget [95% CI]</th><th>Dose, mg/m²</th></tr></thead>
      <tbody>
        <tr v-for="id in [...ARM_ORDER_22].reverse()" :key="id" :class="{ ours: S22.arms[id].ours }">
          <td>{{ S22.arms[id].label }}</td>
          <td class="num">{{ score(S22.arms[id].tc, 3) }} [{{ score(S22.arms[id].tc_lo, 3) }}, {{ score(S22.arms[id].tc_hi, 3) }}]</td>
          <td class="num">{{ days(S22.arms[id].dsn) }} [{{ days(S22.arms[id].dsn_lo) }}, {{ days(S22.arms[id].dsn_hi) }}]</td>
          <td class="num">{{ pct(S22.arms[id].viol, 1) }} [{{ pct(S22.arms[id].viol_lo, 1) }}, {{ pct(S22.arms[id].viol_hi, 1) }}]</td>
          <td class="num">{{ Math.round(S22.arms[id].cum_dose) }}</td>
        </tr>
      </tbody>
    </table>
    <div class="verdict"><b>None of the {{ S22.contrasts.filter((c: any) => c.family === 'confirmatory').length }} pre-registered confirmatory superiority comparisons was established</b> ({{ S22.confirmatory_established }} of 4).
      Secondary, not confirmatory: Bayesian LexTD3 and LexTD3 had higher matched-toxicity tumor control than noise-trained TD3.</div>
    <div class="defs">Test cohort 12: 200 patients × 4 neutrophil models, medium noise, 5 seeds. Intervals: hierarchical bootstrap over patients and seeds. Wide absolute tumor-control intervals reflect differences between patients shared by every strategy; inference uses paired contrasts.</div>
  </div>
</template>

<style scoped>
.b3 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.tbl { position: absolute; left: 56px; top: 372px; width: 540px; border-collapse: collapse; font-size: 12.5px; color: var(--ink); }
.tbl th { text-align: left; font-weight: 700; color: var(--ink2); border-bottom: 1.5px solid var(--gray-light); padding: 3px 4px; font-size: 11.5px; }
.tbl td { padding: 2.5px 4px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
.tbl tr.ours td:first-child { color: var(--red); font-weight: 700; }
.verdict { position: absolute; left: 620px; top: 432px; width: 610px; font-size: 14.5px; line-height: 1.35; color: var(--ink); border-left: 4px solid var(--red); padding-left: 10px; }
.defs { position: absolute; left: 620px; top: 494px; width: 610px; font-size: 12.5px; line-height: 1.35; color: var(--ink2); }
</style>
