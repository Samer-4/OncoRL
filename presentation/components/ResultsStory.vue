<script setup lang="ts">
// Slide 6: the evidence, all from data/research.json (frozen S22 and S21 tables).
// Clicks 1-4: S22 trade-off chart (axes; rule and RL baselines; our methods; the rule -> BLX arrow with both legs).
// Click 5: sensitive subgroup, over-budget share as 100-dot grids. Click 6: S21 literature benchmark (separate
// cohort, earlier model). Click 7: back to S22 with the rule frontier and the next goal (an aspiration, not a result).
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C, markerPath } from '../theme/tokens'
import type { Marker } from '../theme/tokens'
import { linear, range } from '../utils/geom'
import { clipPolyline, ticks } from '../utils/chart'
import { HEAD, S21, S22, days, pct, score } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()

// ------------------------------------------------------------------ S22 scatter
const P = { x0: 110, x1: 720, y0: 452, y1: 52 }
const D22 = { x: [0, 12], y: [0, 0.45] }
const X = linear(D22.x[0], D22.x[1], P.x0, P.x1)
const Y = linear(D22.y[0], D22.y[1], P.y0, P.y1)
type Pt22 = { id: string; m: Marker; r: number; fill: string; stroke: string; lab: [number, number, string]; group: 'base' | 'ours' }
const S22PTS: Pt22[] = [
  { id: 'RULE', m: 'square', r: 10, fill: C.ink, stroke: C.ink, lab: [16, -14, 'start'], group: 'base' },
  { id: 'BTD3', m: 'circle', r: 8, fill: C.gray, stroke: C.gray, lab: [-16, 6, 'end'], group: 'base' },
  { id: 'TD3n', m: 'triangle', r: 8.5, fill: C.gray, stroke: C.gray, lab: [0, 30, 'middle'], group: 'base' },
  { id: 'TD3c', m: 'triangleDown', r: 8.5, fill: C.gray, stroke: C.gray, lab: [14, -14, 'start'], group: 'base' },
  { id: 'LXn', m: 'diamond', r: 10, fill: C.redDark, stroke: C.redDark, lab: [-16, 26, 'end'], group: 'ours' },
  { id: 'BLX', m: 'circle', r: 12, fill: C.red, stroke: C.red, lab: [-18, -16, 'end'], group: 'ours' },
]
const arm = (id: string) => S22.arms[id]
const frontierRuns = clipPolyline(S22.frontier.map((p: any) => ({ x: p.dsn, y: p.tc })), D22.x[0], D22.x[1], D22.y[0], D22.y[1])
  .map(run => run.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(''))
const rule = arm('RULE'); const blx = arm('BLX')
const dDsn = blx.dsn - rule.dsn
const dTc = blx.tc - rule.tc

// ------------------------------------------------------------------ subgroup dot grids
const sens = S22.subgroups.sensitive
const g = reactive({ rule: 0, blx: 0 })
const GRID = range(100).map(i => ({ x: (i % 10) * 26, y: Math.floor(i / 10) * 26 }))
const nRule = Math.round(100 * sens.arms.RULE.viol)
const nBlx = Math.round(100 * sens.arms.BLX.viol)

// ------------------------------------------------------------------ S21 scatter
const Q = { x0: 110, x1: 720, y0: 452, y1: 104 }
const D21 = { x: [0, 16], y: [-0.05, 0.5] }
const X2 = linear(D21.x[0], D21.x[1], Q.x0, Q.x1)
const Y2 = linear(D21.y[0], D21.y[1], Q.y0, Q.y1)
type Pt21 = { id: string; m: Marker; r: number; hollow: boolean; color: string; lab: [number, number, string] }
const S21PTS: Pt21[] = [
  { id: 'RULE', m: 'square', r: 7, hollow: false, color: C.gray, lab: [-12, -10, 'end'] },
  { id: 'TD3', m: 'circle', r: 6.5, hollow: false, color: C.gray, lab: [12, 18, 'start'] },
  { id: 'RTD3', m: 'circle', r: 9, hollow: true, color: C.ink, lab: [-14, 22, 'end'] },
  { id: 'OC_N', m: 'square', r: 9, hollow: true, color: C.ink, lab: [-14, -12, 'end'] },
  { id: 'OC_NN', m: 'diamond', r: 9, hollow: true, color: C.ink, lab: [0, 30, 'middle'] },
  { id: 'MCTS_T', m: 'triangle', r: 9, hollow: true, color: C.ink, lab: [14, 18, 'start'] },
  { id: 'MCTS_G', m: 'triangleDown', r: 9, hollow: true, color: C.ink, lab: [14, 6, 'start'] },
  { id: 'LXn', m: 'diamond', r: 11, hollow: false, color: C.red, lab: [-16, -12, 'end'] },
]
const SHORT21: Record<string, string> = {
  RULE: 'Optimized rule', TD3: 'Standard TD3', RTD3: 'Recurrent TD3', OC_N: 'Nominal optimal control',
  OC_NN: 'Nearest-neighbor optimal control', MCTS_T: 'Tree search (common objective)', MCTS_G: 'Tree search (published objective)', LXn: 'LexTD3 (earlier)',
}
const m21 = (id: string) => S21.matched_toxicity.find((m: any) => m.comparator === id)
// "recurrent TD3 and both optimal-control methods" only if the frozen table calls all three superior
const superiorOver = computed(() => {
  const ids = ['RTD3', 'OC_N', 'OC_NN'].filter(id => m21(id).decision === 'superior')
  if (ids.length === 3) return 'recurrent TD3 and both optimal-control methods'
  return ids.map(id => SHORT21[id]).join(' and ') || 'none of the adapted methods'
})

useSteps(root, (tl, q) => {
  // click 1: axes and how to read them
  tl.to(q('.axes22'), { opacity: 1, duration: 0.5 }, 's0')
  tl.to(q('.read'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, 's0+=0.2')
  tl.addLabel('s1')
  // click 2: the optimized rule and standard RL baselines
  q('.pt22[data-group="base"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.4, ease: 'back.out(2)' }, `s1+=${i * 0.15}`))
  tl.to(q('.note-base'), { opacity: 1, y: 0, duration: 0.4 }, 's1+=0.5')
  tl.addLabel('s2')
  // click 3: our methods
  q('.pt22[data-group="ours"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.5, ease: 'back.out(2)' }, `s2+=${i * 0.25}`))
  tl.to(q('.note-ours'), { opacity: 1, y: 0, duration: 0.4 }, 's2+=0.5')
  tl.addLabel('s3')
  // click 4: rule -> BLX
  tl.to(q('.read, .note-base, .note-ours'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.legs'), { opacity: 1, duration: 0.4 }, 's3+=0.1')
  tl.to(q('.mv .ar-line'), { strokeDashoffset: 0, duration: 0.7, ease: 'power2.inOut' }, 's3+=0.3')
  tl.to(q('.mv .ar-head'), { opacity: 1, duration: 0.15 }, 's3+=0.95')
  tl.to(q('.callout'), { opacity: 1, y: 0, duration: 0.5 }, 's3+=0.6')
  tl.to(q('.method'), { opacity: 1, duration: 0.4 }, 's3+=0.8')
  tl.addLabel('s4')
  // click 5: susceptible subgroup
  tl.to(q('.scene22'), { opacity: 0, duration: 0.4 }, 's4')
  tl.to(q('.sceneSub'), { opacity: 1, duration: 0.4 }, 's4+=0.35')
  tl.to(q('.dot-rule'), { attr: { fill: C.ink, stroke: C.ink }, duration: 0.05, stagger: 0.012 }, 's4+=0.6')
  tl.to(q('.dot-blx'), { attr: { fill: C.red, stroke: C.red }, duration: 0.05, stagger: 0.012 }, 's4+=0.6')
  tl.to(g, { rule: nRule, blx: nBlx, duration: 0.7, ease: 'none' }, 's4+=0.6')
  tl.to(q('.sub-stats'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.18 }, 's4+=1.2')
  tl.addLabel('s5')
  // click 6: S21 benchmark (separate cohort)
  tl.to(q('.sceneSub'), { opacity: 0, duration: 0.4 }, 's5')
  tl.to(q('.scene21'), { opacity: 1, duration: 0.4 }, 's5+=0.35')
  q('.pt21-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.35, ease: 'back.out(2)' }, `s5+=${0.5 + i * 0.08}`))
  tl.to(q('.f21'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.2 }, 's5+=0.9')
  tl.addLabel('s6')
  // click 7: back to S22, frontier and the next goal
  tl.to(q('.scene21'), { opacity: 0, duration: 0.4 }, 's6')
  tl.set(q('.legs, .mv, .callout'), { opacity: 0 }, 's6+=0.4')
  tl.set(q('.pt22:not([data-arm="BLX"])'), { opacity: 0.28 }, 's6+=0.4')
  tl.to(q('.scene22'), { opacity: 1, duration: 0.4 }, 's6+=0.4')
  tl.to(q('.frontier'), { strokeDashoffset: 0, duration: 1.0, ease: 'power1.inOut' }, 's6+=0.7')
  tl.to(q('.frontier-lab'), { opacity: 1, duration: 0.4 }, 's6+=1.3')
  tl.to(q('.goal'), { opacity: 1, duration: 0.5 }, 's6+=1.5')
  tl.to(q('.next'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.2 }, 's6+=1.5')
  tl.addLabel('s7')
}, {
  init: (q) => {
    gsap.set(q('.axes22, .legs, .callout, .method, .sceneSub, .scene21, .frontier-lab, .goal, .mv .ar-head'), { opacity: 0 })
    gsap.set(q('.read, .note-base, .note-ours, .sub-stats, .f21, .next'), { opacity: 0, y: 8 })
    gsap.set(q('.pt22-in, .pt21-in'), { opacity: 0, scale: 0.4, svgOrigin: '0 0' })
    gsap.set(q('.mv .ar-line, .frontier'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
  },
})
</script>

<template>
  <div ref="root" class="s6">
    <!-- ======================= S22 trade-off ======================= -->
    <div class="scene22">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <g class="plot22" :data-x0="D22.x[0]" :data-x1="D22.x[1]" :data-px0="P.x0" :data-px1="P.x1"
           :data-y0="D22.y[0]" :data-y1="D22.y[1]" :data-py0="P.y0" :data-py1="P.y1">
          <g class="axes22">
            <text x="110" y="24" font-size="15" font-weight="700" letter-spacing="1.2" :fill="C.red">S22 · FINAL HELD-OUT TEST</text>
            <line v-for="t in ticks(0, 0.45, 0.1)" :key="`gy${t}`" :x1="P.x0" :x2="P.x1" :y1="Y(t)" :y2="Y(t)" :stroke="C.grid" stroke-width="1.5" />
            <text v-for="t in ticks(0, 0.45, 0.1)" :key="`ty${t}`" :x="P.x0 - 10" :y="Y(t) + 5" text-anchor="end" font-size="15" class="num">{{ t.toFixed(1) }}</text>
            <line v-for="t in ticks(0, 12, 2)" :key="`gx${t}`" :x1="X(t)" :x2="X(t)" :y1="P.y0" :y2="P.y1" :stroke="C.grid" stroke-width="1.5" />
            <text v-for="t in ticks(0, 12, 2)" :key="`tx${t}`" :x="X(t)" :y="P.y0 + 22" text-anchor="middle" font-size="15" class="num">{{ t }}</text>
            <line :x1="P.x0" :x2="P.x1" :y1="P.y0" :y2="P.y0" :stroke="C.ink2" stroke-width="1.5" />
            <line :x1="P.x0" :x2="P.x0" :y1="P.y0" :y2="P.y1" :stroke="C.ink2" stroke-width="1.5" />
            <text :x="(P.x0 + P.x1) / 2" :y="P.y0 + 50" text-anchor="middle" font-size="18" class="t-ink" font-weight="700">Severe-neutropenia days per patient (lower is better)</text>
            <text :x="54" :y="(P.y0 + P.y1) / 2" text-anchor="middle" font-size="18" class="t-ink" font-weight="700" :transform="`rotate(-90 54 ${(P.y0 + P.y1) / 2})`">Tumor control score (higher is better)</text>
            <g transform="translate(150,84)">
              <path d="M30,30 L4,4" :stroke="C.ink2" stroke-width="2.5" /><path d="M0,0 l13,3 l-10,10 Z" :fill="C.ink2" />
              <text x="36" y="38" font-size="15" font-style="italic">better</text>
            </g>
          </g>
          <!-- rule frontier (click 7) -->
          <path v-for="(d, i) in frontierRuns" :key="`fr${i}`" class="frontier" :d="d" pathLength="1" fill="none" :stroke="C.gray" stroke-width="3" />
          <g class="frontier-lab">
            <text :x="X(9.3)" :y="Y(0.43) - 6" text-anchor="middle" font-size="15" class="halo" :fill="C.ink2">tuned dosing rules at other</text>
            <text :x="X(9.3)" :y="Y(0.43) + 12" text-anchor="middle" font-size="15" class="halo" :fill="C.ink2">toxicity levels (rule frontier)</text>
          </g>
          <!-- legs and the arrow from the rule to Bayesian LexTD3 (click 4) -->
          <g class="legs">
            <line :x1="X(rule.dsn)" :x2="X(blx.dsn)" :y1="Y(rule.tc)" :y2="Y(rule.tc)" :stroke="C.gray" stroke-width="2" stroke-dasharray="5 5" />
            <line :x1="X(blx.dsn)" :x2="X(blx.dsn)" :y1="Y(rule.tc)" :y2="Y(blx.tc) - 14" :stroke="C.gray" stroke-width="2" stroke-dasharray="5 5" />
            <text :x="(X(rule.dsn) + X(blx.dsn)) / 2" :y="Y(rule.tc) - 10" text-anchor="middle" font-size="16" font-weight="700" class="t-ink halo">{{ days(dDsn, 1).replace('-', '−') }} days</text>
            <text :x="X(blx.dsn) - 10" :y="(Y(rule.tc) + Y(blx.tc)) / 2 + 4" text-anchor="end" font-size="16" font-weight="700" class="t-ink halo">{{ score(dTc) }} tumor control</text>
          </g>
          <Arrow class="mv" :x1="X(rule.dsn) - 12" :y1="Y(rule.tc) + 8" :x2="X(blx.dsn) + 16" :y2="Y(blx.tc) - 4" :bend="30" :color="C.red" :width="4" :head="16" :drawable="true" />
          <!-- points -->
          <!-- outer group positions the point (never animated); inner group is what GSAP scales -->
          <g v-for="p in S22PTS" :key="p.id" class="pt22" :data-arm="p.id" :data-group="p.group" :data-dsn="arm(p.id).dsn" :data-tc="arm(p.id).tc"
             :transform="`translate(${X(arm(p.id).dsn)},${Y(arm(p.id).tc)})`">
            <g class="pt22-in">
              <title>{{ arm(p.id).label }}: {{ days(arm(p.id).dsn) }} severe days, tumor control {{ score(arm(p.id).tc, 3) }}</title>
              <path class="mark" :d="markerPath(p.m, p.r)" :fill="p.fill" stroke="#fff" stroke-width="2.5" />
              <text :x="p.lab[0]" :y="p.lab[1]" :text-anchor="p.lab[2]" :font-size="p.id === 'BLX' ? 19 : 17" :font-weight="p.group === 'ours' ? 700 : 400"
                    :fill="p.group === 'ours' ? (p.id === 'BLX' ? C.red : C.redDark) : C.ink" class="halo">{{ arm(p.id).label }}</text>
            </g>
          </g>
          <!-- next goal (click 7): an aspiration, not a result -->
          <g class="goal">
            <line :x1="X(blx.dsn)" :x2="X(blx.dsn)" :y1="Y(blx.tc) - 18" :y2="Y(0.42)" :stroke="C.red" stroke-width="3" stroke-dasharray="8 7" />
            <path :d="`M${X(blx.dsn)},${Y(0.42) - 14} l-10,16 h20 Z`" :fill="C.red" />
          </g>
        </g>
      </svg>
      <!-- right column, clicks 1-3 -->
      <div class="col">
        <div class="read"><b>Tumor control score:</b> how much the tumor shrank by day 189. Higher is better.</div>
        <div class="read"><b>Severe-neutropenia days:</b> days with a dangerously low neutrophil count. Lower is better.</div>
        <div class="read goal-line">Goal: the upper left.</div>
        <div class="note-base"><span class="sq ink" />The <b>optimized dosing rule</b> is a strong tuned benchmark, not a record of how every oncologist doses. <span class="sq gray" />Standard RL agents land near it.</div>
        <div class="note-ours"><span class="sq red" />Our methods sit far to the left: much less toxicity.</div>
      </div>
      <!-- right column, click 4 -->
      <div class="col callout">
        <div class="big red">{{ HEAD.dsnReduction }} fewer</div>
        <div class="big-sub">severe-neutropenia days than the optimized rule</div>
        <div class="vs"><b class="num">{{ HEAD.blxDsn }}</b> vs <b class="num">{{ HEAD.ruleDsn }}</b> days</div>
        <div class="honest">Tumor control was lower: <b class="num">{{ HEAD.blxTc }}</b> vs <b class="num">{{ HEAD.ruleTc }}</b>.</div>
      </div>
      <!-- right column, click 7 -->
      <div class="col">
        <div class="next lead">Next goal: improve tumor control while preserving these toxicity benefits.</div>
        <div class="next">The gray line shows what tuned dosing rules reach at each toxicity level. Bayesian LexTD3 sits close to it.</div>
        <div class="next qual">Superiority at matched toxicity over optimized rules and LexTD3 remains unproven. The dashed arrow is a goal, not a result.</div>
      </div>
      <div class="method">{{ S22.cohort.patients }} held-out virtual patients × {{ S22.cohort.anc_models }} neutrophil models · medium observation noise · {{ S22.cohort.seeds }} training seeds per learned method · 95% intervals omitted here for readability (see backup)</div>
    </div>

    <!-- ======================= susceptible subgroup ======================= -->
    <div class="sceneSub">
      <div class="sub-title">What about patients susceptible to neutropenia?</div>
      <div class="sub-sub">Share of susceptible simulated cases that went over the 10-day toxicity budget</div>
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <g v-for="(G, gi) in [{ x: 110, n: nRule, cls: 'dot-rule', lab: 'Optimized dosing rule', val: g.rule, color: C.ink }, { x: 470, n: nBlx, cls: 'dot-blx', lab: 'Bayesian LexTD3', val: g.blx, color: C.red }]" :key="gi"
           :transform="`translate(${G.x},0)`">
          <text x="0" y="148" font-size="56" font-weight="700" class="num" :fill="G.color">{{ Math.round(G.val) }}%</text>
          <text x="0" y="178" font-size="19" font-weight="700" class="t-ink">{{ G.lab }}</text>
          <g transform="translate(10,206)">
            <circle v-for="(d, i) in GRID" :key="i" :class="i < G.n ? G.cls : 'dot-empty'" :cx="d.x" :cy="d.y" r="9.5" fill="#fff" :stroke="C.grayLight" stroke-width="2.5" />
          </g>
        </g>
      </svg>
      <div class="dot-note">Each dot ≈ 1% of the {{ HEAD.sensN }} evaluated susceptible cases (patient × neutrophil model). Not 100 individual patients.</div>
      <div class="col sub-col">
        <div class="sub-stats"><div class="big red">{{ HEAD.sensRel }} fewer</div><div class="big-sub">budget violations in this subgroup</div></div>
        <div class="sub-stats"><b>Mean severe days:</b> <span class="num">{{ days(sens.arms.RULE.dsn) }}</span> with the rule vs <span class="num">{{ days(sens.arms.BLX.dsn) }}</span></div>
        <div class="sub-stats"><b>Tumor control in this subgroup:</b> <span class="num">{{ score(sens.arms.RULE.tc) }}</span> vs <span class="num">{{ score(sens.arms.BLX.tc) }}</span></div>
        <div class="sub-stats small">Descriptive subgroup analysis. Susceptible: more than 10 severe days under 100 mg/m² at every visit.</div>
      </div>
    </div>

    <!-- ======================= S21 literature benchmark ======================= -->
    <div class="scene21">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <text x="110" y="24" font-size="15" font-weight="700" letter-spacing="1.2" class="t-ink">S21 · SEPARATE TEST COHORT · EARLIER MODEL</text>
        <text x="110" y="56" font-size="24" font-weight="700" class="t-ink">Our earlier LexTD3 vs adapted published methods</text>
        <g class="plot21" :data-x0="D21.x[0]" :data-x1="D21.x[1]" :data-px0="Q.x0" :data-px1="Q.x1" :data-y0="D21.y[0]" :data-y1="D21.y[1]" :data-py0="Q.y0" :data-py1="Q.y1">
          <line v-for="t in ticks(0, 0.5, 0.1)" :key="`gy${t}`" :x1="Q.x0" :x2="Q.x1" :y1="Y2(t)" :y2="Y2(t)" :stroke="t === 0 ? C.grayLight : C.grid" stroke-width="1.5" />
          <text v-for="t in ticks(0, 0.5, 0.1)" :key="`ty${t}`" :x="Q.x0 - 10" :y="Y2(t) + 5" text-anchor="end" font-size="15" class="num">{{ t.toFixed(1) }}</text>
          <line v-for="t in ticks(0, 16, 4)" :key="`gx${t}`" :x1="X2(t)" :x2="X2(t)" :y1="Q.y0" :y2="Q.y1" :stroke="C.grid" stroke-width="1.5" />
          <text v-for="t in ticks(0, 16, 4)" :key="`tx${t}`" :x="X2(t)" :y="Q.y0 + 22" text-anchor="middle" font-size="15" class="num">{{ t }}</text>
          <line :x1="Q.x0" :x2="Q.x1" :y1="Q.y0" :y2="Q.y0" :stroke="C.ink2" stroke-width="1.5" />
          <line :x1="Q.x0" :x2="Q.x0" :y1="Q.y0" :y2="Q.y1" :stroke="C.ink2" stroke-width="1.5" />
          <text :x="(Q.x0 + Q.x1) / 2" :y="Q.y0 + 50" text-anchor="middle" font-size="18" class="t-ink" font-weight="700">Severe-neutropenia days per patient</text>
          <text :x="54" :y="(Q.y0 + Q.y1) / 2" text-anchor="middle" font-size="18" class="t-ink" font-weight="700" :transform="`rotate(-90 54 ${(Q.y0 + Q.y1) / 2})`">Tumor control score</text>
          <g v-for="p in S21PTS" :key="p.id" class="pt21" :data-arm="p.id" :data-dsn="S21.arms[p.id].dsn" :data-tc="S21.arms[p.id].tc"
             :transform="`translate(${X2(S21.arms[p.id].dsn)},${Y2(S21.arms[p.id].tc)})`">
            <g class="pt21-in">
              <title>{{ S21.arms[p.id].label }}: {{ days(S21.arms[p.id].dsn) }} severe days, tumor control {{ score(S21.arms[p.id].tc, 3) }}{{ S21.arms[p.id].patients === 100 ? ' (100-patient subset)' : '' }}</title>
              <path class="mark" :d="markerPath(p.m, p.r)" :fill="p.hollow ? '#fff' : p.color" :stroke="p.hollow ? p.color : '#fff'" :stroke-width="p.hollow ? 3 : 2.5" />
              <text :x="p.lab[0]" :y="p.lab[1]" :text-anchor="p.lab[2]" font-size="15.5" :font-weight="p.id === 'LXn' ? 700 : 400" :fill="p.id === 'LXn' ? C.red : (p.hollow ? C.ink : C.ink2)" class="halo">{{ SHORT21[p.id] }}{{ S21.arms[p.id].patients === 100 ? '*' : '' }}</text>
            </g>
          </g>
        </g>
      </svg>
      <div class="col col21">
        <div class="f21 legend21"><span class="mk hollow" /> adapted published methods <span class="mk solid" /> our earlier model</div>
        <div class="f21"><b>At matched toxicity (exploratory):</b> higher tumor control than {{ superiorOver }}.</div>
        <div class="f21"><b>Tree search, common objective:</b> difference inconclusive.</div>
        <div class="f21"><b>Tree search, published objective:</b> less toxicity ({{ days(S21.arms.MCTS_G.dsn) }} days) but almost no tumor control ({{ score(S21.arms.MCTS_G.tc) }}). Outside the range where a fair comparison is possible.</div>
        <div class="f21 small">This compares our earlier model, not final Bayesian LexTD3. Adapted implementations, not exact reproductions.</div>
      </div>
      <div class="method">Separate test cohort ({{ S21.cohort.patients }} patients × {{ S21.cohort.anc_models }} models). *Tree search used {{ S21.cohort.tree_search_patients }} of the patients and a reduced planning budget; on those {{ S21.cohort.tree_search_patients }}, LexTD3 scored {{ score(S21.lxn_on_tree_subset.tc) }} at {{ days(S21.lxn_on_tree_subset.dsn, 1) }} days.</div>
    </div>
  </div>
</template>

<style scoped>
.s6 { position: absolute; inset: 0; }
.scene22, .sceneSub, .scene21 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.col { position: absolute; left: 800px; top: 40px; width: 430px; display: flex; flex-direction: column; gap: 16px; }
.read, .note-base, .note-ours, .next, .f21, .sub-stats { font-size: 19px; line-height: 1.35; color: var(--ink); }
.goal-line { font-weight: 700; color: var(--ink2); }
.note-base { margin-top: 10px; }
.sq { display: inline-block; width: 13px; height: 13px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.sq.ink { background: var(--ink); } .sq.gray { background: var(--gray); margin-left: 4px; } .sq.red { background: var(--red); border-radius: 50%; }
.callout { top: 110px; gap: 8px; }
.big { font-size: 60px; line-height: 1; font-weight: 700; }
.big-sub { font-size: 21px; color: var(--ink); margin-top: 4px; }
.vs { font-size: 26px; color: var(--ink); margin-top: 18px; }
.honest { font-size: 21px; color: var(--ink2); margin-top: 6px; }
.lead { font-size: 25px; font-weight: 700; color: var(--red); line-height: 1.2; }
.qual { color: var(--ink2); font-size: 17px; border-left: 4px solid var(--gray-light); padding-left: 12px; }
.method { position: absolute; left: 110px; top: 520px; width: 1130px; font-size: 14.5px; color: var(--ink2); }
.sub-title { position: absolute; left: 110px; top: 2px; font-size: 30px; font-weight: 700; color: var(--ink); }
.sub-sub { position: absolute; left: 110px; top: 44px; font-size: 19px; color: var(--ink2); }
.dot-note { position: absolute; left: 110px; top: 486px; width: 640px; font-size: 15px; color: var(--ink2); }
.sub-col { top: 104px; gap: 18px; }
.small { font-size: 15.5px !important; color: var(--ink2) !important; }
.col21 { top: 96px; gap: 14px; }
.f21 { font-size: 17.5px; }
.legend21 { font-size: 15.5px; color: var(--ink2); }
.mk { display: inline-block; width: 13px; height: 13px; border-radius: 50%; vertical-align: -1px; margin: 0 4px 0 2px; }
.mk.hollow { border: 2.5px solid var(--ink); }
.mk.solid { background: var(--red); margin-left: 12px; }
</style>
