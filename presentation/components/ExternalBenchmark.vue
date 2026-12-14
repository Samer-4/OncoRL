<script setup lang="ts">
// Slide 18: the separate S21 benchmark (held-out cohort 11, medium noise; EARLIER LexTD3, not Bayesian LexTD3).
// Values from data/research.json s21 (arms, matched_toxicity, lxn_on_tree_subset) and method.s21. Never combined with
// S22. Click 1: the methods on the tumor-control vs toxicity plane. Click 2: what "matched toxicity" means.
// Click 3: the post hoc matched-toxicity contrasts with adjusted intervals and calls. Click 4: the caveats.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C, markerPath } from '../theme/tokens'
import type { Marker } from '../theme/tokens'
import { linear } from '../utils/geom'
import { ticks } from '../utils/chart'
import { METHOD, S21, days, score, signed } from '../data'

const root = ref<HTMLElement>()
const Q = { x0: 120, x1: 600, y0: 404, y1: 56 }
const D = { x: [0, 16], y: [-0.05, 0.5] }
const X = linear(D.x[0], D.x[1], Q.x0, Q.x1)
const Y = linear(D.y[0], D.y[1], Q.y0, Q.y1)
type P = { id: string; m: Marker; r: number; lab: [number, number, string, string]; kind: 'ours' | 'pub' | 'base' }
const PTS: P[] = [
  { id: 'LXn', m: 'diamond', r: 12, kind: 'ours', lab: [-16, -14, 'end', 'Our earlier LexTD3'] },
  { id: 'RULE', m: 'square', r: 10, kind: 'base', lab: [14, -12, 'start', 'Optimized rule'] },
  { id: 'TD3', m: 'triangle', r: 9.5, kind: 'base', lab: [14, 6, 'start', 'Standard TD3'] },
  { id: 'RTD3', m: 'circle', r: 9.5, kind: 'pub', lab: [-14, 20, 'end', 'Recurrent TD3'] },
  { id: 'OC_N', m: 'square', r: 9.5, kind: 'pub', lab: [0, 28, 'middle', 'Nominal OC'] },
  { id: 'OC_NN', m: 'diamond', r: 9.5, kind: 'pub', lab: [-14, -12, 'end', 'Nearest-neighbor OC'] },
  { id: 'MCTS_T', m: 'triangle', r: 9.5, kind: 'pub', lab: [14, 6, 'start', 'Tree search*'] },
  { id: 'MCTS_G', m: 'triangleDown', r: 9.5, kind: 'pub', lab: [14, 6, 'start', 'Tree search, published objective*'] },
]
const NAME: Record<string, string> = { RTD3: 'Recurrent TD3', TD3: 'Standard TD3', OC_N: 'Nominal optimal control', OC_NN: 'Nearest-neighbor OC', RULE: 'Optimized rule', MCTS_T: 'Tree search*', MCTS_G: 'Tree search, published obj.*' }
const ORDER = ['RTD3', 'TD3', 'OC_N', 'OC_NN', 'RULE', 'MCTS_T', 'MCTS_G']
const ROWS = ORDER.map(id => S21.matched_toxicity.find((m: any) => m.comparator === id))
const F = { x0: 900, x1: 1110 }
const FX = linear(-0.05, 0.25, F.x0, F.x1)
const rowY = (i: number) => 92 + i * 42
const callText = (m: any) => (m.claim.startsWith('withheld') ? 'withheld' : m.claim)
const callColor = (m: any) => (m.claim === 'superior' ? C.ink : m.claim.startsWith('withheld') ? C.gray : C.ink2)
const M = METHOD.s21
const sub = S21.lxn_on_tree_subset

useSteps(root, (tl, q) => {
  tl.to(q('.pt-in'), { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.35, ease: 'back.out(2)', stagger: 0.1 }, 's0')
  tl.addLabel('s1')
  tl.to(q('.mt'), { opacity: 1, y: 0, duration: 0.45 }, 's1')
  tl.addLabel('s2')
  tl.to(q('.mt'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(q('.forest'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 0.25))
  tl.to(q('.frow'), { opacity: 1, duration: 0.3, stagger: 0.15 }, T(tl, 's2', 0.4))
  tl.addLabel('s3')
  tl.to(q('.cav > div'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.2 }, 's3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.pt-in'), { opacity: 0, scale: 0.4, svgOrigin: '0 0' })
    gsap.set(q('.forest, .frow'), { opacity: 0 })
    gsap.set(q('.mt, .cav > div'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-ext">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <text x="56" y="18" font-size="14" font-weight="700" letter-spacing="1" :fill="C.ink">SEPARATE STUDY S21 · COHORT {{ S21.cohort.ledger_index }} · {{ S21.cohort.patients }} PATIENTS × {{ S21.cohort.anc_models }} · EARLIER LexTD3, NOT BAYESIAN</text>
      <g class="plot21" :data-x0="D.x[0]" :data-x1="D.x[1]" :data-px0="Q.x0" :data-px1="Q.x1" :data-y0="D.y[0]" :data-y1="D.y[1]" :data-py0="Q.y0" :data-py1="Q.y1">
        <line v-for="t in ticks(0, 0.5, 0.1)" :key="`gy${t}`" :x1="Q.x0" :x2="Q.x1" :y1="Y(t)" :y2="Y(t)" :stroke="C.grid" stroke-width="1.5" />
        <text v-for="t in ticks(0, 0.5, 0.1)" :key="`ty${t}`" :x="Q.x0 - 10" :y="Y(t) + 5" text-anchor="end" font-size="15" class="num">{{ t.toFixed(1) }}</text>
        <text v-for="t in ticks(0, 16, 4)" :key="`tx${t}`" :x="X(t)" :y="Q.y0 + 22" text-anchor="middle" font-size="15" class="num">{{ t }}</text>
        <line :x1="Q.x0" :x2="Q.x1" :y1="Q.y0" :y2="Q.y0" :stroke="C.ink2" stroke-width="2" />
        <line :x1="Q.x0" :x2="Q.x0" :y1="Q.y0" :y2="Q.y1" :stroke="C.ink2" stroke-width="2" />
        <text :x="(Q.x0 + Q.x1) / 2" :y="Q.y0 + 48" text-anchor="middle" font-size="17" font-weight="700" class="t-ink">Severe-neutropenia days</text>
        <text x="62" :y="(Q.y0 + Q.y1) / 2" text-anchor="middle" font-size="17" font-weight="700" class="t-ink" :transform="`rotate(-90 62 ${(Q.y0 + Q.y1) / 2})`">Tumor control</text>
        <g v-for="p in PTS" :key="p.id" class="pt21" :data-arm="p.id" :data-dsn="S21.arms[p.id].dsn" :data-tc="S21.arms[p.id].tc"
           :transform="`translate(${X(S21.arms[p.id].dsn)},${Y(S21.arms[p.id].tc)})`">
          <g class="pt-in">
            <title>{{ S21.arms[p.id].label }}: {{ days(S21.arms[p.id].dsn) }} severe days, tumor control {{ score(S21.arms[p.id].tc, 3) }}{{ S21.arms[p.id].patients === 100 ? ' (100-patient subset)' : '' }}</title>
            <path class="mark" :d="markerPath(p.m, p.r)" :fill="p.kind === 'ours' ? C.red : p.kind === 'base' ? C.ink : '#fff'" :stroke="p.kind === 'pub' ? C.ink : '#fff'" :stroke-width="p.kind === 'pub' ? 2.5 : 2" />
            <text :x="p.lab[0]" :y="p.lab[1]" :text-anchor="p.lab[2]" :font-size="p.kind === 'ours' ? 17 : 14.5" font-weight="700" :fill="p.kind === 'ours' ? C.red : C.ink" class="halo">{{ p.lab[3] }}</text>
          </g>
        </g>
      </g>

      <!-- matched-toxicity contrasts (click 3) -->
      <g class="forest">
        <text x="660" y="44" font-size="16" font-weight="700" class="t-ink">Earlier LexTD3 minus comparator, at matched toxicity</text>
        <text x="660" y="64" font-size="13">post hoc extended frontier · Bonferroni m = 7 · adjusted bootstrap 95% interval</text>
        <line :x1="FX(0)" :x2="FX(0)" y1="76" :y2="rowY(6) + 24" :stroke="C.ink2" stroke-width="1.5" />
        <text v-for="t in [0, 0.1, 0.2]" :key="`f${t}`" :x="FX(t)" :y="rowY(6) + 42" text-anchor="middle" font-size="13" class="num">{{ t === 0 ? '0' : signed(t, 1) }}</text>
      </g>
      <g v-for="(m, i) in ROWS" :key="m.comparator" class="frow" :transform="`translate(0,${rowY(i)})`">
        <text x="660" y="15" font-size="14.5" class="t-ink">{{ NAME[m.comparator] }}</text>
        <line :x1="FX(Math.max(-0.05, m.lo_adj))" :x2="FX(Math.min(0.25, m.hi_adj))" y1="10" y2="10" :stroke="m.claim === 'superior' ? C.red : C.gray" stroke-width="5" stroke-linecap="round" />
        <circle :cx="FX(m.point)" cy="10" r="5.5" fill="#fff" :stroke="m.claim === 'superior' ? C.red : C.ink2" stroke-width="2.5" />
        <text :x="F.x1 + 10" y="15" font-size="13.5" class="t-ink num">{{ signed(m.point, 3) }}</text>
        <text :x="F.x1 + 62" y="15" font-size="13.5" :font-weight="m.claim === 'superior' ? 700 : 400" :fill="callColor(m)">{{ callText(m) }}</text>
      </g>
    </svg>

    <div class="mt">
      <div class="mt-h">Matched toxicity</div>
      <div class="mt-t">Lower-dose methods trade tumor control for safety, so raw tumor control is not a fair comparison. We compare each method's tumor control with what a tuned dosing rule achieves at the <b>same</b> severe-day level: adj = TC − frontier(DSN).</div>
      <div class="mt-t">Our earlier LexTD3 had the lowest toxicity and lower raw tumor control than every comparator except the published-objective tree search.</div>
    </div>
    <div class="cav">
      <div><b>Adapted, not reproduced:</b> no published method was re-implemented exactly.</div>
      <div><b>*Tree search:</b> {{ S21.cohort.tree_search_patients }} of {{ S21.cohort.patients }} patients, {{ M.mcts_simulations }} simulations per decision vs {{ M.maier_simulations[0].toLocaleString('en-US') }} to {{ M.maier_simulations[1].toLocaleString('en-US') }} published. On those patients, LexTD3: TC {{ score(sub.tc) }}, {{ days(sub.dsn, 1) }} days.</div>
      <div><b>Post hoc:</b> the pre-registered frontier started at {{ M.prereg_frontier_lowest_dsn }} days, above LexTD3's toxicity, so its claims were withheld. Withheld: outside common support. Inconclusive: interval includes 0.</div>
    </div>
  </div>
</template>

<style scoped>
.s-ext { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.mt { position: absolute; left: 660px; top: 40px; width: 564px; }
.mt-h { font-size: 22px; font-weight: 700; color: var(--ink); }
.mt-t { font-size: 17px; line-height: 1.38; color: var(--ink); margin-top: 10px; }
.cav { position: absolute; left: 660px; top: 410px; width: 564px; display: flex; flex-direction: column; gap: 5px; }
.cav > div { font-size: 13.5px; line-height: 1.32; color: var(--ink2); }
.cav b { color: var(--ink); }
</style>
