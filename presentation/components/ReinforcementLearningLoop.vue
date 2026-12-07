<script setup lang="ts">
// Slide 4: reinforcement learning inside the simulator (concept illustration).
// Click 1: the agent and what it observes. Click 2: it chooses a continuous dose. Click 3: the patient responds over
// time. Click 4: observations return, and a separate training feedback signal; hidden parameters stay hidden.
// Click 5: the loop repeats over courses and training episodes (counts from data/research.json).
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { linePath, linear, range } from '../utils/geom'
import { TRAIN, int } from '../data'
import PatientFigure from './shared/PatientFigure.vue'
import Arrow from './shared/Arrow.vue'
import Icons from './shared/Icons.vue'

const root = ref<HTMLElement>()
const n = reactive({ course: 1, episode: 1, knob: 0 })

// response mini-charts (illustrative)
const ts = range(61).map(i => i / 60)
const RX = linear(0, 1, 1010, 1226)
const tuY = linear(0.4, 1.05, 206, 128)
const tumorPath = linePath(ts.map(RX), ts.map(t => tuY(1 - 0.45 * (1 - Math.exp(-t / 0.35)))))
const neY = linear(0, 1.1, 352, 270)
const ancAt = (t: number) => Math.max(0.06, 1 - 0.75 * Math.exp(-(((t - 0.35) / 0.12) ** 2) / 2))
const ancPath = linePath(ts.map(RX), ts.map(t => neY(ancAt(t))))
const LABS = [0, 0.33, 0.67, 1]

const TOP = { x1: 352, y1: 168, x2: 716, y2: 168, bend: -62 }
const BOT = { x1: 716, y1: 306, x2: 352, y2: 262, bend: -52 }
const FEED = { x1: 690, y1: 470, x2: 214, y2: 308, bend: -60 }

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0] as SVGPathElement
  // Move a marker along a path. Position is a pure function of the tween's progress, so seeking is exact.
  // `at` is a label plus an offset in seconds; positions are numeric so they can be combined safely.
  const along = (el: Element, path: SVGPathElement, label: string, off: number, dur = 0.9) => {
    const at = tl.labels[label] + off
    const L = path.getTotalLength()
    const pr = { p: 0 }
    const place = () => { const pt = path.getPointAtLength(pr.p * L); gsap.set(el, { x: pt.x, y: pt.y }) }
    tl.fromTo(pr, { p: 0 }, { p: 1, duration: dur, ease: 'power1.inOut', immediateRender: false, onUpdate: place, onStart: place }, at + 0.01)
    tl.fromTo(el, { opacity: 0 }, { opacity: 1, duration: 0.08, immediateRender: false }, at + 0.01) // after the label: a seek to the label never shows it
    tl.to(el, { opacity: 0, duration: 0.15 }, at + dur - 0.1)
  }
  // click 1: agent and observations
  tl.to(q('.agent'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.5, ease: 'back.out(1.5)' }, 's0')
  tl.to(q('.a-bot'), { opacity: 1, duration: 0.4 }, 's0+=0.3')
  tl.to(q('.obs-lab'), { opacity: 1, duration: 0.4 }, 's0+=0.4')
  q('.pk-obs').forEach((p, i) => along(p, one('.a-bot .ar-line'), 's0', 0.6 + i * 0.22))
  tl.addLabel('s1')
  // click 2: a continuous dose
  tl.to(q('.a-top, .dose-lab'), { opacity: 1, duration: 0.4 }, 's1')
  tl.to(n, { knob: 0.68, duration: 0.7, ease: 'power2.out' }, 's1+=0.2')
  q('.pk-dose').forEach((p, i) => along(p, one('.a-top .ar-line'), 's1', 0.8 + i * 0.12, 0.8))
  tl.addLabel('s2')
  // click 3: the response over time
  tl.to(q('.resp'), { opacity: 1, duration: 0.4 }, 's2')
  tl.to(q('.resp-line'), { strokeDashoffset: 0, duration: 1.3, ease: 'none' }, 's2+=0.2')
  tl.to(q('.resp-lab'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.2, stagger: 0.3 }, 's2+=0.3')
  tl.to(q('.pf-tumor-shape'), { scale: 0.7, transformOrigin: '50% 50%', duration: 1.2 }, 's2+=0.2')
  tl.to(q('.pf-cell[data-i="2"] .pf-live, .pf-cell[data-i="7"] .pf-live, .pf-cell[data-i="9"] .pf-live'), { opacity: 0, scale: 0, transformOrigin: '50% 50%', duration: 0.4, stagger: 0.15 }, 's2+=0.5')
  tl.addLabel('s3')
  // click 4: observations and a separate training feedback signal
  q('.pk-obs').forEach((p, i) => along(p, one('.a-bot .ar-line'), 's3', i * 0.18))
  tl.to(q('.outcome'), { opacity: 1, duration: 0.4 }, 's3+=0.3')
  tl.to(q('.a-feed'), { opacity: 1, duration: 0.5 }, 's3+=0.6')
  tl.to(q('.feed-lab'), { opacity: 1, duration: 0.4 }, 's3+=0.8')
  tl.to(q('.hidden-tag'), { opacity: 1, duration: 0.4 }, 's3+=1.0')
  tl.addLabel('s4')
  // click 5: repeat over courses and episodes
  tl.to(q('.obs-lab'), { opacity: 0, duration: 0.3 }, 's4')
  tl.to(q('.counters'), { opacity: 1, duration: 0.3 }, 's4+=0.2')
  for (let k = 0; k < 3; k++) {
    along(q('.pk-loop')[0], one('.a-top .ar-line'), 's4', k * 0.7, 0.35)
    along(q('.pk-loop')[1], one('.a-bot .ar-line'), 's4', 0.35 + k * 0.7, 0.35)
  }
  tl.to(n, { course: 8, duration: 2.1, ease: 'none' }, 's4')
  tl.to(n, { episode: TRAIN.episodes_per_run, duration: 1.4, ease: 'power2.in' }, 's4+=1.0')
  tl.to(q('.pf-tumor-shape'), { scale: 1.15, duration: 0.35, yoyo: true, repeat: 3, ease: 'sine.inOut' }, 's4+=0.9')
  tl.to(q('.loop-head'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, 's4+=2.2')
  tl.to(q('.frozen'), { opacity: 1, duration: 0.5 }, 's4+=2.5')
  tl.addLabel('s5')
}, {
  init: (q) => {
    gsap.set(q('.agent'), { opacity: 0, scale: 0.85, transformOrigin: '50% 50%' })
    gsap.set(q('.a-bot, .a-top, .dose-lab, .obs-lab, .resp, .outcome, .a-feed, .feed-lab, .hidden-tag, .counters, .frozen, .pk-obs, .pk-dose, .pk-loop'), { opacity: 0 })
    gsap.set(q('.resp-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.resp-lab'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.loop-head'), { opacity: 0, y: -10 })
  },
})
</script>

<template>
  <div ref="root" class="s4">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- the virtual patient from slide 3 -->
      <PatientFigure :x="830" :y="112" :s="0.74" :seed="7" />
      <text x="830" y="402" text-anchor="middle" font-size="21" font-weight="700" class="t-ink">Virtual patient</text>

      <!-- agent -->
      <g class="agent">
        <rect x="72" y="118" width="280" height="186" rx="22" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
        <Icons kind="agent" :x="212" :y="180" :s="1.15" />
        <text x="212" y="262" text-anchor="middle" font-size="25" font-weight="700" class="t-ink">RL agent</text>
        <text x="212" y="288" text-anchor="middle" font-size="17">learns a dosing policy</text>
      </g>

      <!-- action: top arc -->
      <Arrow class="a-top" v-bind="TOP" :color="C.gold" :width="4" :head="16" />
      <g class="dose-lab">
        <text x="534" y="70" text-anchor="middle" font-size="21" font-weight="700" class="t-ink">Chooses a dose</text>
        <line x1="470" x2="598" y1="92" y2="92" :stroke="C.grayLight" stroke-width="8" stroke-linecap="round" />
        <line x1="470" :x2="470 + 128 * n.knob" y1="92" y2="92" :stroke="C.gold" stroke-width="8" stroke-linecap="round" />
        <circle :cx="470 + 128 * n.knob" cy="92" r="10" :fill="C.gold" stroke="#fff" stroke-width="3" />
        <text x="534" y="122" text-anchor="middle" font-size="15">any level on a continuous scale</text>
      </g>
      <circle v-for="i in range(4)" :key="`d${i}`" class="pk-dose" r="7" :fill="C.gold" cx="0" cy="0" />

      <!-- observations: bottom arc -->
      <Arrow class="a-bot" v-bind="BOT" :color="C.ink2" :width="3.5" :head="15" />
      <g class="obs-lab">
        <text x="534" y="190" text-anchor="middle" font-size="20" font-weight="700" class="t-ink">Observes</text>
        <Icons kind="blood" :x="446" :y="230" :s="0.8" />
        <Icons kind="scan" :x="534" :y="230" :s="0.85" />
        <Icons kind="doses" :x="622" :y="230" :s="0.85" />
        <text x="446" y="274" text-anchor="middle" font-size="15">blood tests</text>
        <text x="534" y="274" text-anchor="middle" font-size="15">tumor scans</text>
        <text x="622" y="274" text-anchor="middle" font-size="15">past doses</text>
      </g>
      <g v-for="i in range(3)" :key="`o${i}`" class="pk-obs">
        <circle r="9" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
        <circle r="3.5" :fill="[C.red, C.ink2, C.gold][i]" />
      </g>

      <!-- response over time -->
      <g class="resp">
        <text x="1010" y="112" font-size="17" font-weight="700" :fill="C.red">Tumor size</text>
        <line :x1="RX(0)" :x2="RX(1)" y1="210" y2="210" :stroke="C.ink2" stroke-width="1.5" />
        <text x="1010" y="254" font-size="17" font-weight="700" :fill="C.blue">Neutrophils</text>
        <rect :x="RX(0)" :y="neY(0.25)" :width="RX(1) - RX(0)" :height="352 - neY(0.25)" :fill="C.redLight" />
        <line :x1="RX(0)" :x2="RX(1)" y1="352" y2="352" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="RX(1)" y="372" text-anchor="end" font-size="14">days after the dose</text>
      </g>
      <path class="resp-line" :d="tumorPath" pathLength="1" fill="none" :stroke="C.red" stroke-width="3.5" />
      <path class="resp-line" :d="ancPath" pathLength="1" fill="none" :stroke="C.blue" stroke-width="3.5" />
      <circle v-for="t in LABS" :key="t" class="resp-lab" :cx="RX(t)" :cy="neY(ancAt(t))" r="6" fill="#fff" :stroke="C.ink" stroke-width="2.5" />

      <!-- training feedback, separate from what the policy observes -->
      <g class="outcome">
        <rect x="690" y="436" width="300" height="64" rx="14" :fill="C.redLight" />
        <text x="708" y="463" font-size="17" font-weight="700" :fill="C.redDark">Simulated outcome</text>
        <text x="708" y="487" font-size="15" class="t-ink">tumor size · severe-neutropenia days</text>
        <path d="M830,414 v18" :stroke="C.redDark" stroke-width="2.5" /><path d="M830,436 l-6,-9 h12 Z" :fill="C.redDark" />
      </g>
      <Arrow class="a-feed" v-bind="FEED" :color="C.red" :width="3" :head="14" :dashed="true" />
      <g class="feed-lab">
        <text x="440" y="462" text-anchor="middle" font-size="17" font-weight="700" :fill="C.redDark">Training feedback (reward)</text>
        <text x="440" y="482" text-anchor="middle" font-size="15">used only while learning, never shown as an input</text>
      </g>
      <g class="hidden-tag">
        <Icons kind="lock" :x="958" :y="24" :s="0.9" />
        <text x="976" y="30" font-size="16" class="t-ink">True patient parameters stay hidden</text>
      </g>

      <!-- loop over courses and episodes -->
      <circle class="pk-loop" r="8" :fill="C.gold" />
      <circle class="pk-loop" r="8" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
      <g class="counters">
        <text x="534" y="196" text-anchor="middle" font-size="15">treatment course</text>
        <text x="534" y="232" text-anchor="middle" font-size="34" font-weight="700" class="t-ink num">{{ Math.round(n.course) }}</text>
        <text x="534" y="262" text-anchor="middle" font-size="15">training episode</text>
        <text x="534" y="294" text-anchor="middle" font-size="26" font-weight="700" class="num" :fill="C.red">{{ int(n.episode) }}</text>
      </g>
    </svg>
    <div class="loop-head">Learn from consequences. Improve future decisions.</div>
    <div class="frozen">Learning happens only in simulation. In the demo, the trained policy is frozen: it reads new observations and updates its patient estimates, but does not retrain.</div>
  </div>
</template>

<style scoped>
.s4 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.loop-head { position: absolute; left: 56px; top: 0; width: 360px; font-size: 26px; line-height: 1.15; font-weight: 700; color: var(--red); }
.frozen { position: absolute; left: 56px; top: 520px; width: 1170px; font-size: 16px; color: var(--ink2); }
</style>
