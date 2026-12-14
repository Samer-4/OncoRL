<script setup lang="ts">
// Slide 7: the decision problem as implemented (src/oncorl/v2rl/env.py, configs/v2rl/pilot.yaml; values from
// data/research.json method.env). The whole loop starts as a faint skeleton; each click activates one part.
// Click 1: hidden state vs observation (partial observability). Click 2: the agent, the requested dose and the protocol
// check that turns it into the administered dose. Click 3: the transition (21 days after a dose, 7 after a hold), the
// horizon and the training signals. Click 4: three thresholds that must not be confused.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { METHOD } from '../data'
import Arrow from './shared/Arrow.vue'
import Icons from './shared/Icons.vue'
import NodeBox from './shared/NodeBox.vue'

const root = ref<HTMLElement>()
const E = METHOD.env
const R1 = { y: 14, h: 178 }
const R2 = { y: 262, h: 134 }
const scans = [0, 63, 126, E.evaluation_day].join(', ')
const THRESH = [
  { k: 'th-sev', big: `${E.severe_anc} × 10⁹/L`, t: 'Severe-neutropenia threshold', s: 'true ANC below it counts as a toxicity day', c: C.red },
  { k: 'th-hold', big: `${E.anc_hold_threshold} × 10⁹/L`, t: 'Mandatory pre-dose hold', s: 'measured ANC at the visit; no dose below it', c: '#7A5E33' },
  { k: 'th-bud', big: `${METHOD.lex.budget_days} days`, t: 'Research toxicity budget', s: 'severe days per patient over 189 days', c: C.ink },
]

useSteps(root, (tl, q) => {
  const on = (sel: string, at: number) => tl.to(q(sel), { opacity: 1, duration: 0.45, stagger: 0.12 }, at)
  // click 1: hidden state and what is measured
  on('.p-s', T(tl, 's0'))
  on('.p-so', T(tl, 's0', 0.35))
  on('.p-o', T(tl, 's0', 0.6))
  tl.to(q('.lock'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.35, ease: 'back.out(2)' }, T(tl, 's0', 0.3))
  tl.to(q('.pomdp-tag'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's0', 1.0))
  tl.addLabel('s1')
  // click 2: decide, then the protocol check
  on('.p-oa', T(tl, 's1'))
  on('.p-a', T(tl, 's1', 0.25))
  on('.p-ar', T(tl, 's1', 0.55))
  on('.p-r', T(tl, 's1', 0.75))
  on('.p-rp', T(tl, 's1', 1.05))
  on('.p-p', T(tl, 's1', 1.25))
  tl.addLabel('s2')
  // click 3: the transition, the horizon and the training signals
  on('.p-pt', T(tl, 's2'))
  on('.p-t', T(tl, 's2', 0.25))
  on('.p-ts', T(tl, 's2', 0.6))
  tl.to(q('.fb'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's2', 0.9))
  tl.addLabel('s3')
  // click 4: three thresholds
  tl.to(q('.th'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, T(tl, 's3'))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.part'), { opacity: 0.16 })
    gsap.set(q('.lock'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
    gsap.set(q('.pomdp-tag, .fb, .th'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-pomdp">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- row 1: hidden state -> observation -> agent -->
      <g class="part p-s">
        <NodeBox :x="56" :y="R1.y" :w="330" :h="R1.h" tone="hidden" title="Hidden state sₜ" :title-size="22" :line-size="15.5"
                 :lines="['drug amounts (3-compartment PK)', 'neutrophil maturation chain', 'tumor lesion sizes', 'patient parameters + neutrophil model']" />
      </g>
      <g class="lock"><Icons kind="lock" :x="360" :y="R1.y + 28" :s="0.9" /></g>
      <g class="part p-so">
        <Arrow :x1="392" :y1="R1.y + 89" :x2="494" :y2="R1.y + 89" :color="C.ink2" :width="3" />
        <text x="443" :y="R1.y + 74" text-anchor="middle" font-size="15" font-weight="700" class="t-ink">measured</text>
        <text x="443" :y="R1.y + 114" text-anchor="middle" font-size="13.5">noisy, some</text>
        <text x="443" :y="R1.y + 130" text-anchor="middle" font-size="13.5">labs missing</text>
      </g>
      <g class="part p-o">
        <NodeBox :x="500" :y="R1.y" :w="340" :h="R1.h" tone="blue" title="Observation oₜ" :title-size="22" :line-size="15.5"
                 :lines="['measured ANC: visits + days 7, 14', `scans on days ${scans}`, 'own dosing record, time', '27 features (+16 belief features)']" />
      </g>
      <g class="part p-oa"><Arrow :x1="846" :y1="R1.y + 89" :x2="938" :y2="R1.y + 89" :color="C.ink2" :width="3" /></g>
      <g class="part p-a">
        <NodeBox :x="944" :y="R1.y" :w="280" :h="R1.h" tone="ink" title="Agent μφ(oₜ)" :title-size="22" :line-size="15.5"
                 :lines="['deterministic TD3 actor', 'sees oₜ, never sₜ', 'one decision per visit']" />
      </g>

      <!-- row 2: requested dose -> protocol -> transition -->
      <g class="part p-ar">
        <Arrow :x1="1084" :y1="R1.y + R1.h + 6" :x2="1084" :y2="R2.y - 6" :color="C.gold" :width="3.5" />
        <text x="1098" :y="(R1.y + R1.h + R2.y) / 2 + 6" font-size="15" font-weight="700" :fill="C.gold">aₜ</text>
      </g>
      <g class="part p-r">
        <NodeBox :x="944" :y="R2.y" :w="280" :h="R2.h" tone="gold" title="Requested dose aₜ" :title-size="21" :line-size="15.5"
                 :lines="['continuous, any value', `from 0 to ${E.max_dose} mg/m²`]" />
      </g>
      <g class="part p-rp"><Arrow :x1="938" :y1="R2.y + 67" :x2="852" :y2="R2.y + 67" :color="C.gold" :width="3.5" /></g>
      <g class="part p-p">
        <NodeBox :x="530" :y="R2.y" :w="316" :h="R2.h" tone="gray" title="Protocol check" :title-size="21" :line-size="15.5"
                 :lines="[`measured ANC < ${E.anc_hold_threshold} → hold`, `request < ${E.min_administered_dose} mg/m² → hold`, 'otherwise give the request']" />
      </g>
      <g class="part p-pt">
        <Arrow :x1="524" :y1="R2.y + 67" :x2="392" :y2="R2.y + 67" :color="C.ink2" :width="3" />
        <text x="458" :y="R2.y + 52" text-anchor="middle" font-size="15" font-weight="700" class="t-ink">administered</text>
        <text x="458" :y="R2.y + 92" text-anchor="middle" font-size="13.5">0 or {{ E.min_administered_dose }} to {{ E.max_dose }}</text>
      </g>
      <g class="part p-t">
        <NodeBox :x="56" :y="R2.y" :w="330" :h="R2.h" tone="hidden" title="Simulator advances" :title-size="21" :line-size="15.5"
                 :lines="[`dose given: ${E.cycle_days}-day course`, `hold: re-check after ${E.hold_days} days`, `decisions until day ${E.horizon_days}`, `outcome scored on day ${E.evaluation_day}`]" />
      </g>
      <g class="part p-ts">
        <Arrow :x1="221" :y1="R2.y - 6" :x2="221" :y2="R1.y + R1.h + 6" :color="C.ink2" :width="3" />
        <text x="234" :y="(R1.y + R1.h + R2.y) / 2 + 6" font-size="15" font-weight="700" class="t-ink">sₜ₊₁</text>
      </g>

      <!-- POMDP tag (click 1) -->
      <g class="pomdp-tag">
        <rect x="500" :y="R1.y + R1.h + 14" width="340" height="40" rx="20" fill="#fff" :stroke="C.red" stroke-width="2" />
        <text x="670" :y="R1.y + R1.h + 40" text-anchor="middle" font-size="17" font-weight="700" :fill="C.redDark">POMDP: the agent acts on oₜ, not sₜ</text>
      </g>
    </svg>

    <div class="fb">
      <b>Training signals</b> from the true state, never observed: tumor reward r<sub>T</sub> = −Δ ln SLD · toxicity cost c = severe days ÷ {{ E.cost_unit_days }} · γ = {{ E.gamma_per_cycle }}
    </div>
    <div class="ths">
      <div v-for="t in THRESH" :key="t.k" class="th" :class="t.k">
        <div class="th-big" :style="{ color: t.c }">{{ t.big }}</div>
        <div class="th-t">{{ t.t }}</div>
        <div class="th-s">{{ t.s }}</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.s-pomdp { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.fb { position: absolute; left: 56px; right: 56px; top: 406px; font-size: 16px; line-height: 1.3; color: var(--ink2); text-align: center; }
.fb b { color: var(--ink); }
.ths { position: absolute; left: 56px; right: 56px; top: 446px; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 24px; }
.th { border-top: 4px solid var(--gray-light); padding-top: 6px; }
.th.th-sev { border-color: var(--red); }
.th.th-hold { border-color: var(--gold); }
.th.th-bud { border-color: var(--ink); }
.th-big { font-size: 28px; line-height: 1.05; font-weight: 700; }
.th-t { font-size: 18px; font-weight: 700; color: var(--ink); margin-top: 3px; }
.th-s { font-size: 15px; color: var(--ink2); margin-top: 1px; }
</style>
