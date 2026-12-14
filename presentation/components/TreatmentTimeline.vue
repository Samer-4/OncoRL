<script setup lang="ts">
// Slide 9: one real treatment course from the demo cache (data/research.json demo.trajectories: patient P02, Hansson
// 2010 neutrophil model, medium noise, Bayesian LexTD3 seed 0; the optimized rule for comparison).
// Click 1: days 0 to 66, first four doses. Click 2: the rest of the course, to day 189.
// Click 3: the optimized rule's course on the same patient, for comparison.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linear } from '../utils/geom'
import { DEMO } from '../data'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const TR = DEMO.trajectories
const BLX = TR.blx
const RULE = TR.rule_opt
const END = BLX.anc.length - 1 // day 189
const ph = reactive({ day: 0, rule: 0 })

const X = linear(0, END, 340, 1210)
const DOSE = { base: 122, h: 78 }
const tY = linear(0.2, 1.05, 276, 176)
const aY = linear(0, 6, 438, 318)
const VISIT_DAYS = BLX.visits.map((v: any) => v.day)
const BAR_W = 22

const pts = (vals: number[], f: (v: number) => number, upTo: number) => {
  const n = Math.floor(upTo)
  const out: string[] = []
  for (let d = 0; d <= Math.min(n, END); d++) out.push(`${out.length ? 'L' : 'M'}${X(d).toFixed(1)},${f(vals[d]).toFixed(1)}`)
  if (upTo > n && n < END) {
    const v = vals[n] + (vals[n + 1] - vals[n]) * (upTo - n)
    out.push(`L${X(upTo).toFixed(1)},${f(v).toFixed(1)}`)
  }
  return out.join('')
}
const ancPath = computed(() => pts(BLX.anc, aY, ph.day))
const tumPath = computed(() => pts(BLX.tumour_rel, tY, ph.day))
const ruleAnc = pts(RULE.anc, aY, END)
const ruleTum = pts(RULE.tumour_rel, tY, END)
const grow = (d: number) => Math.max(0, Math.min(1, (ph.day - d) / 1.5))
const shrinkText = (o: any) => `${100 - Math.round(100 + o.pct_change_d189)}%` // as the demo displays it
const CUT = { lab: BLX.labs.find((l: any) => l[0] === 49), visit: BLX.visits.find((v: any) => v.day === 63) }
// every visit administered the requested dose (no protocol or requested holds in this course), so bars are both
const ALL_GIVEN = BLX.visits.every((v: any) => v.status === 'given') && DEMO.outcomes.P02.blx.forced_holds === 0 && DEMO.outcomes.P02.blx.requested_holds === 0
const SEV = BLX.severe_intervals as [number, number][]
const sevW = (a: number, b: number) => Math.max(0, X(Math.min(b, ph.day)) - X(a))
// the agent's own belief at three visits (the same cached records as backup 11 and the demo's belief panel)
const BEL = DEMO.belief_example.visits.filter((v: any) => DEMO.belief_example.shown_days.includes(v.day))
const pText = (p: number) => (p * 100 < 0.5 ? '<1%' : `${Math.round(p * 100)}%`)

useSteps(root, (tl, q) => {
  tl.to(ph, { day: 66, duration: 3.2, ease: 'none' }, T(tl, 's0', 0.2))
  tl.to(q('.cut'), { opacity: 1, duration: 0.4 }, T(tl, 's0', 3.3))
  tl.addLabel('s1')
  tl.to(ph, { day: END, duration: 3.6, ease: 'none' }, T(tl, 's1', 0.1))
  tl.to(q('.end-lab, .cmp-blx'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's1', 3.6))
  tl.addLabel('s2')
  tl.to(q('.cut'), { opacity: 0, duration: 0.3 }, 's2')
  tl.to(ph, { rule: 1, duration: 0.7 }, 's2')
  tl.to(q('.cmp-rule'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's2', 0.5))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.cut, .end-lab'), { opacity: 0 })
    gsap.set(q('.cmp-blx, .cmp-rule'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s09">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <PatientFigure :x="150" :y="8" :s="0.34" :seed="7" />

      <!-- lane titles and guides -->
      <text :x="X(0)" y="24" font-size="19" font-weight="700" :fill="C.gold">Dose (mg/m²)</text>
      <text v-if="ALL_GIVEN" :x="X(0) + 132" y="24" font-size="14" class="t-ink">requested = administered: no holds in this course</text>
      <line :x1="X(0)" :x2="X(END)" :y1="DOSE.base" :y2="DOSE.base" :stroke="C.ink2" stroke-width="1.5" />
      <text :x="X(0)" y="160" font-size="19" font-weight="700" :fill="C.red">Tumor size</text>
      <line :x1="X(0)" :x2="X(END)" :y1="tY(1)" :y2="tY(1)" :stroke="C.grayLight" stroke-width="2" stroke-dasharray="5 5" />
      <text :x="X(END)" :y="tY(1) - 6" text-anchor="end" font-size="14">starting size</text>
      <text :x="X(0)" y="302" font-size="19" font-weight="700" :fill="C.blue">Neutrophils</text>
      <text :x="X(END)" y="302" font-size="14.5" text-anchor="end">line: true simulated count (hidden from the agent) · dots: measured tests it sees</text>
      <rect :x="X(0)" :y="aY(TR.severe_threshold_anc)" :width="X(END) - X(0)" :height="aY(0) - aY(TR.severe_threshold_anc)" :fill="C.redLight" />
      <rect :x="X(0)" :y="aY(0) + 34" width="18" height="12" rx="2" :fill="C.redLight" :stroke="C.red" stroke-width="1" />
      <text :x="X(0) + 26" :y="aY(0) + 45" font-size="15" font-weight="700" :fill="C.redDark">severe neutropenia</text>
      <line :x1="X(0)" :x2="X(END)" :y1="aY(0)" :y2="aY(0)" :stroke="C.ink2" stroke-width="1.5" />
      <g v-for="d in [...VISIT_DAYS, END]" :key="`t${d}`">
        <line :x1="X(d)" :x2="X(d)" :y1="aY(0)" :y2="aY(0) + 6" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="X(d)" :y="aY(0) + 24" text-anchor="middle" font-size="15" class="num">{{ d }}</text>
      </g>
      <text :x="X(END)" :y="aY(0) + 46" text-anchor="end" font-size="15">treatment day</text>

      <!-- severe-neutropenia time (true ANC below 0.5), revealed with the playhead -->
      <rect v-for="([a, b], i) in SEV" :key="`sv${i}`" :x="X(a)" :y="aY(6)" :width="sevW(a, b)" :height="aY(0) - aY(6)" :fill="C.red" opacity="0.13" />

      <!-- the optimized rule, for comparison (click 3) -->
      <g :opacity="ph.rule">
        <rect v-for="v in RULE.visits" :key="`r${v.day}`" :x="X(v.day) + BAR_W + 3" :y="DOSE.base - DOSE.h * v.dose / 100" :width="BAR_W" :height="DOSE.h * v.dose / 100" rx="3" fill="#fff" :stroke="C.gray" stroke-width="2" />
        <path :d="ruleTum" fill="none" :stroke="C.gray" stroke-width="2.5" stroke-dasharray="6 5" />
        <path :d="ruleAnc" fill="none" :stroke="C.gray" stroke-width="2" stroke-dasharray="6 5" />
      </g>

      <!-- Bayesian LexTD3 on P02 -->
      <g class="lanes">
        <g v-for="v in BLX.visits" :key="`b${v.day}`" class="bar" :data-day="v.day" :data-dose="v.dose">
          <rect :x="X(v.day) + 1" :y="DOSE.base - DOSE.h * v.dose / 100 * grow(v.day)" :width="BAR_W" :height="DOSE.h * v.dose / 100 * grow(v.day)" rx="3" :fill="C.gold" />
          <text :x="X(v.day) + 1 + BAR_W / 2" :y="DOSE.base - DOSE.h * v.dose / 100 - 7" text-anchor="middle" font-size="15" font-weight="700" class="t-ink num" :opacity="grow(v.day)">{{ Math.round(v.dose) }}</text>
        </g>
        <path :d="tumPath" fill="none" :stroke="C.red" stroke-width="4" stroke-linejoin="round" />
        <path :d="ancPath" fill="none" :stroke="C.blue" stroke-width="3.5" stroke-linejoin="round" />
        <circle v-for="l in BLX.labs" :key="`l${l[0]}`" :cx="X(l[0])" :cy="aY(Math.min(6, l[1]))" r="5" fill="#fff" :stroke="C.ink" stroke-width="2" :opacity="ph.day >= l[0] ? 1 : 0" />
        <line v-if="ph.day > 0" :x1="X(ph.day)" :x2="X(ph.day)" y1="34" :y2="aY(0)" :stroke="C.ink2" stroke-width="1.5" stroke-dasharray="3 4" />
      </g>

      <!-- click 1: a very low blood count, then a much lower dose -->
      <g class="cut">
        <circle :cx="X(CUT.lab[0])" :cy="aY(CUT.lab[1])" r="11" fill="none" :stroke="C.red" stroke-width="3" />
        <rect :x="X(CUT.visit.day) - 4" :y="DOSE.base - 24" :width="BAR_W + 10" height="30" rx="6" fill="none" :stroke="C.red" stroke-width="3" />
        <path :d="`M${X(CUT.lab[0]) + 8},${aY(CUT.lab[1]) - 12} C${X(CUT.lab[0]) + 30},300 ${X(CUT.visit.day) + 12},220 ${X(CUT.visit.day) + 12},${DOSE.base + 12}`" fill="none" :stroke="C.red" stroke-width="2.5" stroke-dasharray="6 5" />
        <text :x="X(CUT.visit.day) + 40" :y="DOSE.base - 70" font-size="18" font-weight="700" :fill="C.redDark">a very low blood count,</text>
        <text :x="X(CUT.visit.day) + 40" :y="DOSE.base - 48" font-size="18" font-weight="700" :fill="C.redDark">then a much lower dose</text>
      </g>

      <!-- end of course (click 2) -->
      <g class="end-lab">
        <text :x="X(END) - 4" :y="tY(BLX.tumour_rel[END]) - 14" text-anchor="end" font-size="18" font-weight="700" :fill="C.red">shrank {{ shrinkText(BLX) }}</text>
      </g>
    </svg>

    <div class="who">
      <div class="who-t">Virtual patient {{ TR.patient }}</div>
      <div class="who-s">The demo's default patient</div>
      <div class="who-n">One illustrative simulation example, not evidence of overall performance</div>
    </div>
    <div class="bel">
      <div class="bel-h">Agent's belief: P(tolerates full dose within budget)</div>
      <div v-for="v in BEL" :key="v.day" class="bel-r" :style="{ opacity: ph.day >= v.day && ph.day > 0 ? 1 : 0 }">
        <span>day {{ v.day }}</span><b class="num">{{ pText(v.p_tolerant) }}</b><span>dose {{ Math.round(v.dose) }}</span>
      </div>
    </div>
    <div class="cmp-box">
      <div class="cmp cmp-blx"><span class="key solid" /><b>Bayesian LexTD3</b><br><span class="num">{{ BLX.dsn_days }}</span> severe days · tumor shrank {{ shrinkText(BLX) }}</div>
      <div class="cmp cmp-rule"><span class="key ghost" /><b>Optimized rule</b><br><span class="num">{{ RULE.dsn_days }}</span> severe days · tumor shrank {{ shrinkText(RULE) }}</div>
    </div>
  </div>
</template>

<style scoped>
.s09 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.who { position: absolute; left: 56px; top: 136px; width: 250px; }
.bel { position: absolute; left: 56px; top: 278px; width: 262px; }
.bel-h { font-size: 13.5px; font-weight: 700; color: var(--ink); line-height: 1.25; }
.bel-r { display: flex; align-items: baseline; gap: 10px; font-size: 14px; color: var(--ink2); margin-top: 2px; }
.bel-r span:first-child { width: 48px; }
.bel-r b { width: 42px; font-size: 18px; color: var(--red); }
.who-t { font-size: 22px; font-weight: 700; color: var(--ink); }
.who-s { font-size: 16px; color: var(--ink2); margin-top: 2px; }
.who-n { font-size: 15px; line-height: 1.3; color: var(--ink2); margin-top: 12px; border-left: 3px solid var(--gray-light); padding-left: 10px; }
.cmp-box { position: absolute; left: 56px; top: 386px; width: 262px; display: flex; flex-direction: column; gap: 10px; }
.cmp { font-size: 16px; line-height: 1.32; color: var(--ink); }
.cmp b { font-size: 17px; }
.key { display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 7px; vertical-align: -1px; }
.key.solid { background: var(--gold); }
.key.ghost { background: #fff; border: 2px solid var(--gray); }
</style>
