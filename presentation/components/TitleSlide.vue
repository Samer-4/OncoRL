<script setup lang="ts">
// Slide 1: what we built. The agent and the virtual patient, with dosing as the interaction between them.
// Click 1: a dose travels to the patient and the response returns; the project's status (research, simulation only).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { along, T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range } from '../utils/geom'
import AgentFigure from './shared/AgentFigure.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const DOSE = 'M850,262 Q938,170 1022,236'
const BACK = 'M1022,366 Q938,452 850,342'
const STATUS = [
  { t1: 'Built on published', t2: 'research', ok: true, x: 672 },
  { t1: 'Evaluated in', t2: 'simulation', ok: true, x: 900 },
  { t1: 'Not clinically', t2: 'tested', ok: false, x: 1078 },
]

useSteps(root, (tl, q) => {
  const dose = q('.p-dose path.ar')[0] as SVGPathElement
  const back = q('.p-back path.ar')[0] as SVGPathElement
  q('.pk-dose').forEach((p, i) => along(tl, p, dose, T(tl, 's0', i * 0.22), 0.8))
  tl.to(q('.pf-haze'), { opacity: 0.1, duration: 0.6 }, T(tl, 's0', 0.8))
  q('.pk-back').forEach((p, i) => along(tl, p, back, T(tl, 's0', 1.1 + i * 0.22), 0.8))
  tl.to(q('.pf-haze'), { opacity: 0, duration: 0.6 }, T(tl, 's0', 1.5))
  tl.to(q('.st'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.18, ease: 'power2.out' }, T(tl, 's0', 0.9))
  tl.addLabel('s1')
}, {
  init: (q) => {
    gsap.set(q('.pk-dose, .pk-back'), { opacity: 0 })
    gsap.set(q('.st'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s01">
    <div class="band" />
    <div class="tag"><span>Research project</span><i /><span>Simulation-based</span></div>
    <h1 class="title">Onco<span class="red">RL</span></h1>
    <div class="subtitle">Learning to personalize chemotherapy dosing</div>
    <div class="question">A reinforcement learning agent that learns to personalize chemotherapy dosing, balancing tumor control against toxicity. Simulation-based research.</div>
    <div class="people">
      <div class="names">Samer Ahmed · Akashdeep Madhusudhan</div>
      <div class="adv">CS5180 Reinforcement Learning · Prof. Yifan Hu</div>
      <div class="uni">Khoury College of Computer Sciences · <b>Northeastern University</b></div>
    </div>

    <svg class="stage-svg" viewBox="0 0 1280 680" width="1280" height="680">
      <AgentFigure :x="756" :y="302" :s="0.92" label="Dosing agent" />
      <PatientFigure :x="1118" :y="138" :s="0.88" :seed="7" label="Virtual patient" />
      <g class="p-dose">
        <path class="ar" :d="DOSE" fill="none" :stroke="C.gold" stroke-width="4" stroke-linecap="round" />
        <path d="M1032,246 l-16,-2 l8,-13 Z" :fill="C.gold" />
        <text x="936" y="186" text-anchor="middle" font-size="21" font-weight="700" :fill="C.gold">dose</text>
      </g>
      <g class="p-back">
        <path class="ar" :d="BACK" fill="none" :stroke="C.ink2" stroke-width="3" stroke-dasharray="7 6" />
        <path d="M840,333 l16,1 l-7,13 Z" :fill="C.ink2" />
        <text x="936" y="448" text-anchor="middle" font-size="19" font-weight="700" class="t-ink">response</text>
      </g>
      <circle v-for="i in range(3)" :key="`d${i}`" class="pk-dose" r="8" :fill="C.gold" />
      <g v-for="i in range(2)" :key="`b${i}`" class="pk-back"><circle r="9" fill="#fff" :stroke="C.ink" stroke-width="2.5" /><circle r="3.5" :fill="C.blue" /></g>

      <!-- project status (click 1) -->
      <g v-for="(s, i) in STATUS" :key="i" :transform="`translate(${s.x},560)`"><g class="st">
        <circle cx="14" cy="-6" r="14" :fill="s.ok ? C.red : '#fff'" :stroke="s.ok ? C.red : C.ink2" stroke-width="2.5" />
        <path v-if="s.ok" d="M7,-6 l5,5 l9,-10" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
        <line v-else x1="7" x2="21" y1="-6" y2="-6" :stroke="C.ink2" stroke-width="3" stroke-linecap="round" />
        <text x="38" y="-8" font-size="18" font-weight="700" class="t-ink">{{ s.t1 }}</text>
        <text x="38" y="14" font-size="18" font-weight="700" class="t-ink">{{ s.t2 }}</text>
      </g></g>
    </svg>
  </div>
</template>

<style scoped>
.s01 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.band { position: absolute; left: 0; right: 0; top: 0; height: 10px; background: var(--red); }
.tag {
  position: absolute; left: 72px; top: 142px; display: flex; align-items: center; gap: 12px;
  font-size: 16px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--red);
  border: 2px solid var(--red); border-radius: 6px; padding: 6px 14px 5px;
}
.tag i { display: inline-block; width: 2px; height: 16px; background: var(--red); }
.title { position: absolute; left: 66px; top: 188px; font-size: 136px !important; line-height: 1 !important; letter-spacing: -0.02em; }
.subtitle { position: absolute; left: 72px; top: 336px; width: 580px; font-size: 34px; line-height: 1.15; font-weight: 700; color: var(--ink2); }
.question { position: absolute; left: 72px; top: 428px; width: 560px; font-size: 19px; line-height: 1.35; color: var(--ink); border-left: 4px solid var(--red); padding-left: 12px; }
.people { position: absolute; left: 72px; top: 520px; width: 640px; }
.names { font-size: 24px; font-weight: 700; color: var(--ink); }
.adv { font-size: 19px; color: var(--ink); margin-top: 6px; }
.uni { font-size: 18px; color: var(--ink2); margin-top: 4px; }
.uni b { color: var(--red); }
</style>
