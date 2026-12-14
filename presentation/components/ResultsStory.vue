<script setup lang="ts">
// Slide 17: the S22 evidence, all from data/research.json (frozen S22 tables; test cohort 12, medium noise).
// Start: axes. Click 1: the better direction. Click 2: the rule and the standard TD3 variants. Click 3: our two
// lexicographic methods. Click 4: the dense rule frontier. Click 5: toxicity findings (mean severe days, over budget).
// Click 6: the susceptible subgroup (defined from a fixed full-dose schedule, independent of any learned policy).
// Click 7: tumor control and the statistical interpretation (0 of 4 confirmatory comparisons established).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C, markerPath } from '../theme/tokens'
import type { Marker } from '../theme/tokens'
import { linear } from '../utils/geom'
import { clipPolyline, ticks } from '../utils/chart'
import { HEAD, METHOD, S22, contrast, days, score, signed } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()

const P = { x0: 132, x1: 720, y0: 446, y1: 50 }
const D22 = { x: [0, 12], y: [0, 0.45] }
const X = linear(D22.x[0], D22.x[1], P.x0, P.x1)
const Y = linear(D22.y[0], D22.y[1], P.y0, P.y1)
type Pt22 = { id: string; m: Marker; r: number; fill: string; group: 'base' | 'ours'; lab?: [number, number, string, string] }
const S22PTS: Pt22[] = [
  { id: 'RULE', m: 'square', r: 11, fill: C.ink, group: 'base', lab: [16, -14, 'start', 'Optimized dosing rule'] },
  { id: 'BTD3', m: 'circle', r: 9, fill: C.gray, group: 'base' },
  { id: 'TD3c', m: 'triangleDown', r: 9.5, fill: C.gray, group: 'base' },
  { id: 'TD3n', m: 'triangle', r: 9.5, fill: C.gray, group: 'base', lab: [6, 34, 'middle', 'Standard TD3 variants'] },
  { id: 'LXn', m: 'diamond', r: 11, fill: C.redDark, group: 'ours', lab: [-16, 28, 'end', 'LexTD3'] },
  { id: 'BLX', m: 'circle', r: 13.5, fill: C.red, group: 'ours', lab: [-20, -16, 'end', 'Bayesian LexTD3'] },
]
const arm = (id: string) => S22.arms[id]
const rule = arm('RULE'); const blx = arm('BLX')
const frontier = clipPolyline(S22.frontier.map((p: any) => ({ x: p.dsn, y: p.tc })), D22.x[0], D22.x[1], D22.y[0], D22.y[1])
  .map(run => run.map((p, i) => `${i ? 'L' : 'M'}${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(''))
const H4 = contrast('BLX-RULE')
const S1 = contrast('BLX-TD3n'); const S2 = contrast('LXn-TD3n')
const conf = S22.contrasts.filter((c: any) => c.family === 'confirmatory').length

useSteps(root, (tl, q) => {
  // click 1: the better direction
  tl.to(q('.better'), { opacity: 1, duration: 0.5 }, 's0')
  tl.to(q('.better .ar-line'), { strokeDashoffset: 0, duration: 0.6 }, T(tl, 's0', 0.2))
  tl.to(q('.better .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's0', 0.75))
  tl.addLabel('s1')
  // click 2: the baselines
  q('.pt22[data-group="base"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.4, ease: 'back.out(2)' }, T(tl, 's1', i * 0.15)))
  tl.addLabel('s2')
  // click 3: our methods
  q('.pt22[data-group="ours"] .pt22-in').forEach((el, i) => tl.to(el, { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.5, ease: 'back.out(2)' }, T(tl, 's2', i * 0.3)))
  tl.to(q('.ring'), { opacity: 1, scale: 1, svgOrigin: '0 0', duration: 0.5 }, T(tl, 's2', 0.8))
  tl.addLabel('s3')
  // click 4: the dense rule frontier
  tl.to(q('.better'), { opacity: 0.35, duration: 0.3 }, 's3')
  tl.to(q('.front path'), { strokeDashoffset: 0, duration: 1.0, ease: 'power1.inOut' }, T(tl, 's3', 0.1))
  tl.to(q('.front-lab'), { opacity: 1, duration: 0.4 }, T(tl, 's3', 0.8))
  tl.addLabel('s4')
  // click 5: toxicity findings
  tl.to(q('.leg'), { opacity: 1, duration: 0.4 }, 's4')
  tl.to(q('.mv .ar-line'), { strokeDashoffset: 0, duration: 0.7, ease: 'power2.inOut' }, T(tl, 's4', 0.2))
  tl.to(q('.mv .ar-head'), { opacity: 1, duration: 0.15 }, T(tl, 's4', 0.85))
  tl.to(q('.callout'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's4', 0.6))
  tl.addLabel('s5')
  // click 6: susceptible cases
  tl.to(q('.sens'), { opacity: 1, y: 0, duration: 0.5 }, 's5')
  tl.addLabel('s6')
  // click 7: tumor control and the statistics
  tl.to(q('.callout, .sens'), { opacity: 0, duration: 0.35 }, 's6')
  tl.to(q('.stats > div'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, T(tl, 's6', 0.35))
  tl.addLabel('s7')
}, {
  init: (q) => {
    gsap.set(q('.better, .leg, .front-lab, .ar-head'), { opacity: 0 })
    gsap.set(q('.callout, .sens, .stats > div'), { opacity: 0, y: 10 })
    gsap.set(q('.pt22-in'), { opacity: 0, scale: 0.4, svgOrigin: '0 0' })
    gsap.set(q('.ring'), { opacity: 0, scale: 0.5, svgOrigin: '0 0' })
    gsap.set(q('.better .ar-line, .mv .ar-line, .front path'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
  },
})
</script>

<template>
  <div ref="root" class="s10">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <g class="plot22" :data-x0="D22.x[0]" :data-x1="D22.x[1]" :data-px0="P.x0" :data-px1="P.x1"
         :data-y0="D22.y[0]" :data-y1="D22.y[1]" :data-py0="P.y0" :data-py1="P.y1">
        <text :x="P.x0" y="22" font-size="16" font-weight="700" letter-spacing="1" :fill="C.red">HELD-OUT TEST · {{ S22.cohort.patients }} NEW VIRTUAL PATIENTS × {{ S22.cohort.anc_models }} NEUTROPHIL MODELS · {{ S22.cohort.seeds }} SEEDS</text>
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
        <text :x="(P.x0 + P.x1) / 2" :y="P.y0 + 58" text-anchor="middle" font-size="21" class="t-ink" font-weight="700">Mean severe-neutropenia days (lower is better)</text>
        <text x="56" :y="(P.y0 + P.y1) / 2" text-anchor="middle" font-size="21" class="t-ink" font-weight="700" :transform="`rotate(-90 56 ${(P.y0 + P.y1) / 2})`">Tumor control (higher is better)</text>

        <!-- the dense rule frontier (click 4) -->
        <g class="front"><path v-for="(d, i) in frontier" :key="`f${i}`" :d="d" pathLength="1" fill="none" :stroke="C.gray" stroke-width="3" /></g>
        <g class="front-lab">
          <text :x="X(10.2)" :y="Y(0.445)" text-anchor="middle" font-size="15" font-weight="700" :fill="C.ink2" class="halo">dense rule frontier</text>
          <text :x="X(10.2)" :y="Y(0.445) + 18" text-anchor="middle" font-size="13.5" :fill="C.ink2" class="halo">best tuned rule at each toxicity</text>
        </g>

        <!-- the move from the rule to Bayesian LexTD3 (click 5) -->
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
      </g>
    </svg>

    <!-- right column -->
    <div class="col callout">
      <div class="big red">{{ HEAD.dsnReduction }}</div>
      <div class="big-sub">fewer mean severe-neutropenia days than the optimized rule</div>
      <div class="vs"><b class="num">{{ HEAD.blxDsn }}</b> vs <b class="num">{{ HEAD.ruleDsn }}</b> days</div>
      <div class="vs2"><b class="num">{{ HEAD.violBlx }}</b> vs <b class="num">{{ HEAD.violRule }}</b> of cases over the {{ METHOD.lex.budget_days }}-day research budget: {{ HEAD.violRel }} fewer, relatively</div>
    </div>
    <div class="col sens">
      <div class="big2"><span class="num">{{ HEAD.sensRule }}</span> <span class="vs-w">vs</span> <span class="red num">{{ HEAD.sensBlx }}</span></div>
      <div class="big-sub">of susceptible cases over budget: rule vs Bayesian LexTD3</div>
      <div class="who">Exploratory. Susceptible = more than {{ METHOD.lex.budget_days }} severe days under a fixed full dose every visit, for the same patient, model and noise ({{ HEAD.sensN }} of {{ S22.cohort.configurations }} cases): defined without any learned policy.</div>
    </div>
    <div class="col stats">
      <div class="st-k">Tumor control</div>
      <div class="st-l"><b>Lower:</b> <span class="num">{{ HEAD.blxTc3 }}</span> vs <span class="num">{{ HEAD.ruleTc3 }}</span> for the optimized rule</div>
      <div class="st-k">At matched toxicity (dense frontier)</div>
      <div class="st-l">Bayesian LexTD3 − rule <span class="num">{{ signed(H4.point, 3) }}</span>, adjusted interval [<span class="num">{{ signed(H4.lo_adj, 3) }}, {{ signed(H4.hi_adj, 3) }}</span>]: <b>{{ H4.decision }}</b>. <b>{{ S22.confirmatory_established }} of {{ conf }}</b> confirmatory superiority comparisons established.</div>
      <div class="st-l">Secondary: both lexicographic methods beat noise-trained TD3 at matched toxicity (<span class="num">{{ signed(S1.point, 3) }}</span>, <span class="num">{{ signed(S2.point, 3) }}</span>).</div>
      <div class="st-n">Fewer simulated severe days are not fewer infections, hospitalizations or deaths.</div>
    </div>
  </div>
</template>

<style scoped>
.s10 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.col { position: absolute; left: 792px; width: 432px; display: flex; flex-direction: column; }
.callout { top: 34px; }
.big { font-size: 96px; line-height: 0.95; font-weight: 700; }
.big2 { font-size: 64px; line-height: 1; font-weight: 700; color: var(--ink); }
.vs-w { font-size: 30px; color: var(--ink2); margin: 0 4px; }
.big-sub { font-size: 23px; line-height: 1.2; color: var(--ink); margin-top: 8px; font-weight: 700; }
.vs { font-size: 21px; color: var(--ink2); margin-top: 8px; }
.vs2 { font-size: 17px; line-height: 1.3; color: var(--ink2); margin-top: 10px; border-left: 4px solid var(--red); padding-left: 10px; }
.vs b, .vs2 b { color: var(--ink); }
.sens { top: 300px; }
.who { font-size: 14.5px; line-height: 1.32; color: var(--ink2); margin-top: 8px; }
.stats { top: 30px; gap: 4px; }
.st-k { font-size: 13.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--red); margin-top: 12px; }
.st-k:first-child { margin-top: 0; }
.st-l { font-size: 18px; line-height: 1.35; color: var(--ink); }
.st-n { font-size: 15px; line-height: 1.32; color: var(--ink2); margin-top: 18px; border-left: 4px solid var(--gray-light); padding-left: 10px; }
</style>
