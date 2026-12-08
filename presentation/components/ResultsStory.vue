<script setup lang="ts">
// Slide 10: the evidence, all from data/research.json (frozen S22 and S21 tables).
// Start: the S22 axes. Click 1: the better direction. Click 2: the rule and the other RL agents, then our methods.
// Click 3: 53% fewer severe-neutropenia days. Click 4: susceptible cases over budget, 57% vs 14%.
// Click 5: S21, the earlier model against adapted published methods (separate cohort). Click 6: back to S22, the
// honest caveats and the next goal (an aspiration, not a result).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C, markerPath } from '../theme/tokens'
import type { Marker } from '../theme/tokens'
import { linear } from '../utils/geom'
import { ticks } from '../utils/chart'
import { HEAD, S21, S22, days, score } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()

// ------------------------------------------------------------------ S22 scatter
const P = { x0: 132, x1: 720, y0: 446, y1: 50 }
const D22 = { x: [0, 12], y: [0, 0.45] }
const X = linear(D22.x[0], D22.x[1], P.x0, P.x1)
const Y = linear(D22.y[0], D22.y[1], P.y0, P.y1)
type Pt22 = { id: string; m: Marker; r: number; fill: string; group: 'base' | 'ours'; lab?: [number, number, string, string] }
const S22PTS: Pt22[] = [
  { id: 'RULE', m: 'square', r: 11, fill: C.ink, group: 'base', lab: [16, -14, 'start', 'Optimized dosing rule'] },
  { id: 'BTD3', m: 'circle', r: 9, fill: C.gray, group: 'base' },
  { id: 'TD3c', m: 'triangleDown', r: 9.5, fill: C.gray, group: 'base' },
  { id: 'TD3n', m: 'triangle', r: 9.5, fill: C.gray, group: 'base', lab: [6, 34, 'middle', 'Other RL agents'] },
  { id: 'LXn', m: 'diamond', r: 11, fill: C.redDark, group: 'ours', lab: [-16, 28, 'end', 'LexTD3'] },
  { id: 'BLX', m: 'circle', r: 13.5, fill: C.red, group: 'ours', lab: [-20, -16, 'end', 'Bayesian LexTD3'] },
]
const arm = (id: string) => S22.arms[id]
const rule = arm('RULE'); const blx = arm('BLX')

// ------------------------------------------------------------------ S21 scatter (separate cohort, earlier model)
const Q = { x0: 132, x1: 720, y0: 446, y1: 96 }
const D21 = { x: [0, 16], y: [-0.05, 0.5] }
const X2 = linear(D21.x[0], D21.x[1], Q.x0, Q.x1)
const Y2 = linear(D21.y[0], D21.y[1], Q.y0, Q.y1)
type Pt21 = { id: string; m: Marker; r: number; hollow: boolean; lab: [number, number, string, string] }
const S21PTS: Pt21[] = [
  { id: 'RTD3', m: 'circle', r: 10, hollow: true, lab: [-16, 6, 'end', 'Recurrent TD3'] },
  { id: 'OC_N', m: 'square', r: 10, hollow: true, lab: [0, 30, 'middle', ''] },
  { id: 'OC_NN', m: 'diamond', r: 10, hollow: true, lab: [-10, -20, 'middle', 'Optimal control (2 versions)'] },
  { id: 'MCTS_T', m: 'triangle', r: 10, hollow: true, lab: [16, 6, 'start', 'Tree search*'] },
  { id: 'MCTS_G', m: 'triangleDown', r: 10, hollow: true, lab: [16, 6, 'start', 'Tree search, published objective*'] },
  { id: 'LXn', m: 'diamond', r: 12, hollow: false, lab: [-18, -14, 'end', 'Our earlier LexTD3'] },
]
const m21 = (id: string) => S21.matched_toxicity.find((m: any) => m.comparator === id)
const superior3 = ['RTD3', 'OC_N', 'OC_NN'].every(id => m21(id).decision === 'superior')

useSteps(root, (tl, q) => {
  // click 1: the better direction
  tl.to(q('.better'), { opacity: 1, duration: 0.5 }, 's0')
  tl.to(q('.better .ar-line'), { strokeDashoffset: 0, duration: 0.6 }, T(tl, 's0', 0.2))
  tl.to(q('.better .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's0', 0.75))
  tl.addLabel('s1')
  // click 2: the baselines, then our methods
  q('.pt22[data-group="base"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.4, ease: 'back.out(2)' }, T(tl, 's1', i * 0.15)))
  q('.pt22[data-group="ours"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.5, ease: 'back.out(2)' }, T(tl, 's1', 1.0 + i * 0.3)))
  tl.to(q('.ring'), { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.5 }, T(tl, 's1', 1.8))
  tl.addLabel('s2')
  // click 3: 53% fewer severe-neutropenia days
  tl.to(q('.leg'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.mv .ar-line'), { strokeDashoffset: 0, duration: 0.7, ease: 'power2.inOut' }, T(tl, 's2', 0.2))
  tl.to(q('.mv .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's2', 0.85))
  tl.to(q('.callout'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's2', 0.6))
  tl.addLabel('s3')
  // click 4: susceptible cases over the budget
  tl.to(q('.sens'), { opacity: 1, y: 0, duration: 0.5 }, 's3')
  tl.addLabel('s4')
  // click 5: S21 (separate cohort, earlier model)
  tl.to(q('.scene22, .callout, .sens'), { opacity: 0, duration: 0.4 }, 's4')
  tl.to(q('.scene21'), { opacity: 1, duration: 0.4 }, T(tl, 's4', 0.35))
  q('.pt21-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.35, ease: 'back.out(2)' }, T(tl, 's4', 0.5 + i * 0.1)))
  tl.to(q('.f21'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.2 }, T(tl, 's4', 0.9))
  tl.addLabel('s5')
  // click 6: back to S22, the caveats and the next goal
  tl.to(q('.scene21, .f21'), { opacity: 0, duration: 0.4 }, 's5')
  tl.set(q('.leg, .mv'), { opacity: 0 }, T(tl, 's5', 0.4))
  tl.set(q('.pt22[data-group="base"]:not([data-arm="RULE"])'), { opacity: 0.3 }, T(tl, 's5', 0.4))
  tl.to(q('.scene22'), { opacity: 1, duration: 0.4 }, T(tl, 's5', 0.4))
  tl.to(q('.cav'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.3 }, T(tl, 's5', 0.6))
  tl.to(q('.goal'), { opacity: 1, duration: 0.5 }, T(tl, 's5', 1.4))
  tl.to(q('.goal .ar-line'), { strokeDashoffset: 0, duration: 0.6 }, T(tl, 's5', 1.4))
  tl.to(q('.goal .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's5', 1.95))
  tl.addLabel('s6')
}, {
  init: (q) => {
    gsap.set(q('.better, .leg, .scene21, .goal, .ar-head'), { opacity: 0 })
    gsap.set(q('.callout, .sens, .f21, .cav'), { opacity: 0, y: 10 })
    gsap.set(q('.pt22-in, .pt21-in'), { opacity: 0, scale: 0.4, svgOrigin: '0 0' })
    gsap.set(q('.ring'), { opacity: 0, scale: 0.5, svgOrigin: '0 0' })
    gsap.set(q('.better .ar-line, .mv .ar-line, .goal .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
  },
})
</script>

<template>
  <div ref="root" class="s10">
    <!-- ======================= S22 trade-off ======================= -->
    <div class="scene22">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <g class="plot22" :data-x0="D22.x[0]" :data-x1="D22.x[1]" :data-px0="P.x0" :data-px1="P.x1"
           :data-y0="D22.y[0]" :data-y1="D22.y[1]" :data-py0="P.y0" :data-py1="P.y1">
          <text :x="P.x0" y="22" font-size="16" font-weight="700" letter-spacing="1" :fill="C.red">FINAL HELD-OUT TEST · {{ S22.cohort.patients }} NEW VIRTUAL PATIENTS × {{ S22.cohort.anc_models }} NEUTROPHIL MODELS</text>
          <!-- better region (click 1) -->
          <g class="better">
            <rect :x="P.x0 + 1" :y="P.y1" :width="X(4.2) - P.x0" :height="Y(0.3) - P.y1" :fill="C.goldLight" />
            <text :x="P.x0 + 16" :y="P.y1 + 30" font-size="20" font-weight="700" :fill="C.ink">better</text>
            <Arrow :x1="X(3.6)" :y1="Y(0.31) - 6" :x2="P.x0 + 30" :y2="P.y1 + 46" :color="C.ink" :width="3.5" :head="15" :drawable="true" />
          </g>
          <line v-for="t in ticks(0, 0.45, 0.1)" :key="`gy${t}`" :x1="P.x0" :x2="P.x1" :y1="Y(t)" :y2="Y(t)" :stroke="C.grid" stroke-width="1.5" />
          <text v-for="t in ticks(0, 0.45, 0.1)" :key="`ty${t}`" :x="P.x0 - 12" :y="Y(t) + 6" text-anchor="end" font-size="17" class="num">{{ t.toFixed(1) }}</text>
          <text v-for="t in ticks(0, 12, 2)" :key="`tx${t}`" :x="X(t)" :y="P.y0 + 26" text-anchor="middle" font-size="17" class="num">{{ t }}</text>
          <line :x1="P.x0" :x2="P.x1" :y1="P.y0" :y2="P.y0" :stroke="C.ink2" stroke-width="2" />
          <line :x1="P.x0" :x2="P.x0" :y1="P.y0" :y2="P.y1" :stroke="C.ink2" stroke-width="2" />
          <text :x="(P.x0 + P.x1) / 2" :y="P.y0 + 58" text-anchor="middle" font-size="21" class="t-ink" font-weight="700">Severe-neutropenia days (lower is better)</text>
          <text x="56" :y="(P.y0 + P.y1) / 2" text-anchor="middle" font-size="21" class="t-ink" font-weight="700" :transform="`rotate(-90 56 ${(P.y0 + P.y1) / 2})`">Tumor control (higher is better)</text>

          <!-- the move from the rule to Bayesian LexTD3 (click 3) -->
          <g class="leg">
            <line :x1="X(rule.dsn) - 14" :x2="X(blx.dsn) + 18" :y1="Y(rule.tc)" :y2="Y(rule.tc)" :stroke="C.gray" stroke-width="2" stroke-dasharray="5 5" />
          </g>
          <Arrow class="mv" :x1="X(rule.dsn) - 14" :y1="Y(rule.tc) + 10" :x2="X(blx.dsn) + 20" :y2="Y(blx.tc) - 6" :bend="30" :color="C.red" :width="4" :head="16" :drawable="true" />

          <!-- points: the outer group positions the point (never animated); the inner group is what GSAP scales -->
          <g v-for="p in S22PTS" :key="p.id" class="pt22" :data-arm="p.id" :data-group="p.group" :data-dsn="arm(p.id).dsn" :data-tc="arm(p.id).tc"
             :transform="`translate(${X(arm(p.id).dsn)},${Y(arm(p.id).tc)})`">
            <circle v-if="p.id === 'BLX'" class="ring" r="24" fill="none" :stroke="C.red" stroke-width="3" />
            <g class="pt22-in">
              <title>{{ arm(p.id).label }}: {{ days(arm(p.id).dsn) }} severe days, tumor control {{ score(arm(p.id).tc, 3) }}</title>
              <path class="mark" :d="markerPath(p.m, p.r)" :fill="p.fill" stroke="#fff" stroke-width="2.5" />
              <text v-if="p.lab" :x="p.lab[0]" :y="p.lab[1]" :text-anchor="p.lab[2]" :font-size="p.group === 'ours' ? 21 : 19" font-weight="700"
                    :fill="p.group === 'ours' ? (p.id === 'BLX' ? C.red : C.redDark) : (p.id === 'RULE' ? C.ink : C.ink2)" class="halo">{{ p.lab[3] }}</text>
            </g>
          </g>

          <!-- the next goal (click 6): an aspiration, not a result -->
          <g class="goal">
            <Arrow :x1="X(blx.dsn)" :y1="Y(blx.tc) - 30" :x2="X(blx.dsn)" :y2="Y(0.42)" :color="C.red" :width="4" :head="17" :drawable="true" />
            <text :x="X(blx.dsn) + 16" :y="Y(0.405)" font-size="19" font-weight="700" :fill="C.red" class="halo">next goal</text>
          </g>
        </g>
      </svg>
    </div>

    <!-- ======================= S21 benchmark ======================= -->
    <div class="scene21">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <text :x="Q.x0" y="22" font-size="16" font-weight="700" letter-spacing="1" class="t-ink">EARLIER STUDY · SEPARATE TEST COHORT · OUR EARLIER MODEL</text>
        <g class="plot21" :data-x0="D21.x[0]" :data-x1="D21.x[1]" :data-px0="Q.x0" :data-px1="Q.x1" :data-y0="D21.y[0]" :data-y1="D21.y[1]" :data-py0="Q.y0" :data-py1="Q.y1">
          <line v-for="t in ticks(0, 0.5, 0.1)" :key="`gy${t}`" :x1="Q.x0" :x2="Q.x1" :y1="Y2(t)" :y2="Y2(t)" :stroke="C.grid" stroke-width="1.5" />
          <text v-for="t in ticks(0, 0.5, 0.1)" :key="`ty${t}`" :x="Q.x0 - 12" :y="Y2(t) + 6" text-anchor="end" font-size="17" class="num">{{ t.toFixed(1) }}</text>
          <text v-for="t in ticks(0, 16, 4)" :key="`tx${t}`" :x="X2(t)" :y="Q.y0 + 26" text-anchor="middle" font-size="17" class="num">{{ t }}</text>
          <line :x1="Q.x0" :x2="Q.x1" :y1="Q.y0" :y2="Q.y0" :stroke="C.ink2" stroke-width="2" />
          <line :x1="Q.x0" :x2="Q.x0" :y1="Q.y0" :y2="Q.y1" :stroke="C.ink2" stroke-width="2" />
          <text :x="(Q.x0 + Q.x1) / 2" :y="Q.y0 + 58" text-anchor="middle" font-size="21" class="t-ink" font-weight="700">Severe-neutropenia days</text>
          <text x="56" :y="(Q.y0 + Q.y1) / 2" text-anchor="middle" font-size="21" class="t-ink" font-weight="700" :transform="`rotate(-90 56 ${(Q.y0 + Q.y1) / 2})`">Tumor control</text>
          <g v-for="p in S21PTS" :key="p.id" class="pt21" :data-arm="p.id" :data-dsn="S21.arms[p.id].dsn" :data-tc="S21.arms[p.id].tc"
             :transform="`translate(${X2(S21.arms[p.id].dsn)},${Y2(S21.arms[p.id].tc)})`">
            <g class="pt21-in">
              <title>{{ S21.arms[p.id].label }}: {{ days(S21.arms[p.id].dsn) }} severe days, tumor control {{ score(S21.arms[p.id].tc, 3) }}{{ S21.arms[p.id].patients === 100 ? ' (100-patient subset)' : '' }}</title>
              <path class="mark" :d="markerPath(p.m, p.r)" :fill="p.hollow ? '#fff' : C.red" :stroke="p.hollow ? C.ink : '#fff'" :stroke-width="p.hollow ? 3 : 2.5" />
              <text v-if="p.lab[3]" :x="p.lab[0]" :y="p.lab[1]" :text-anchor="p.lab[2]" :font-size="p.hollow ? 17 : 20" font-weight="700" :fill="p.hollow ? C.ink : C.red" class="halo">{{ p.lab[3] }}</text>
            </g>
          </g>
        </g>
      </svg>
    </div>

    <!-- ======================= right column ======================= -->
    <div class="col callout">
      <div class="big red">{{ HEAD.dsnReduction }}</div>
      <div class="big-sub">fewer severe-neutropenia days than the optimized rule</div>
      <div class="vs"><b class="num">{{ HEAD.blxDsn }}</b> vs <b class="num">{{ HEAD.ruleDsn }}</b> days on average</div>
    </div>
    <div class="col sens">
      <div class="big2"><span class="num">{{ HEAD.sensRule }}</span> <span class="vs-w">vs</span> <span class="red num">{{ HEAD.sensBlx }}</span></div>
      <div class="big-sub">of susceptible cases went over our research toxicity budget</div>
      <div class="who">optimized rule vs Bayesian LexTD3 · {{ HEAD.sensN }} susceptible cases</div>
    </div>
    <div class="col col21">
      <div class="f21 h21">Our earlier version vs adapted published methods</div>
      <div class="f21 lead21">Promising exploratory results at matched toxicity</div>
      <div v-if="superior3" class="f21">Higher tumor control than recurrent TD3 and both optimal-control methods at the same toxicity. Tree-search comparisons were inconclusive or not comparable.</div>
      <div class="f21 small">Separate test cohort · adapted implementations, not exact reproductions · *tree search ran on {{ S21.cohort.tree_search_patients }} of the {{ S21.cohort.patients }} patients; on those {{ S21.cohort.tree_search_patients }}, our earlier LexTD3 scored {{ score(S21.lxn_on_tree_subset.tc) }} at {{ days(S21.lxn_on_tree_subset.dsn, 1) }} days</div>
    </div>
    <div class="col cavs">
      <div class="cav"><b>Lower tumor control</b> than the optimized rule: <span class="num">{{ HEAD.blxTc }}</span> vs <span class="num">{{ HEAD.ruleTc }}</span></div>
      <div class="cav"><b>Superiority at matched toxicity</b> remains unproven</div>
      <div class="cav next">Next: improve tumor control while keeping the toxicity benefits</div>
    </div>
  </div>
</template>

<style scoped>
.s10 { position: absolute; inset: 0; }
.scene22, .scene21 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.col { position: absolute; left: 792px; width: 432px; display: flex; flex-direction: column; }
.callout { top: 44px; }
.big { font-size: 96px; line-height: 0.95; font-weight: 700; }
.big2 { font-size: 64px; line-height: 1; font-weight: 700; color: var(--ink); }
.vs-w { font-size: 30px; color: var(--ink2); margin: 0 4px; }
.big-sub { font-size: 24px; line-height: 1.2; color: var(--ink); margin-top: 8px; font-weight: 700; }
.vs { font-size: 21px; color: var(--ink2); margin-top: 10px; }
.sens { top: 290px; }
.who { font-size: 17px; color: var(--ink2); margin-top: 8px; }
.col21 { top: 60px; gap: 14px; }
.f21 { font-size: 19px; line-height: 1.32; color: var(--ink); }
.h21 { font-size: 27px; line-height: 1.15; font-weight: 700; }
.lead21 { font-size: 24px; font-weight: 700; color: var(--red); }
.small { font-size: 15.5px; color: var(--ink2); }
.cavs { top: 70px; gap: 22px; }
.cav { font-size: 24px; line-height: 1.25; color: var(--ink); border-left: 5px solid var(--gray-light); padding-left: 16px; }
.cav.next { border-color: var(--red); color: var(--red); font-weight: 700; font-size: 27px; }
</style>
