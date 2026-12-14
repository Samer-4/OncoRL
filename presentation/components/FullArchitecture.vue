<script setup lang="ts">
// Slide 13: Bayesian Lexicographic TD3 as implemented (docs/research/bayes_lex_architecture.md; bayeslex/train.py,
// policy.py, learners.py; anc_first/learner.py). Start: faint skeleton. Click 1: the decision path at every visit
// (measured history -> filter -> 16 belief features, + 27 measured features -> 43 -> actor -> requested dose).
// Click 2: protocol check, administered dose, simulator, new measurements. Click 3: the training-only path (replay,
// objective critics, P-hat, gate, selected gradient, targets). Click 4: evaluation mode and the three roles.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { METHOD, TRAIN } from '../data'
import Arrow from './shared/Arrow.vue'
import Icons from './shared/Icons.vue'
import NodeBox from './shared/NodeBox.vue'

const root = ref<HTMLElement>()
const E = METHOD.env
const H = METHOD.td3
const R = { y: 34, h: 104 }
const LANE = { y: 228, h: 270 }

useSteps(root, (tl, q) => {
  const on = (sel: string, at: number) => tl.to(q(sel), { opacity: 1, duration: 0.4, stagger: 0.08 }, at)
  // click 1: decision path
  on('.k-hist', T(tl, 's0'))
  on('.k-hb', T(tl, 's0', 0.3))
  on('.k-bel', T(tl, 's0', 0.5))
  on('.k-base', T(tl, 's0', 0.7))
  on('.k-cat', T(tl, 's0', 1.0))
  on('.k-act', T(tl, 's0', 1.3))
  on('.k-req', T(tl, 's0', 1.6))
  tl.addLabel('s1')
  // click 2: protocol, environment, loop
  on('.k-prot', T(tl, 's1'))
  on('.k-adm', T(tl, 's1', 0.3))
  on('.k-env', T(tl, 's1', 0.5))
  on('.k-loop', T(tl, 's1', 0.8))
  tl.addLabel('s2')
  // click 3: training-only path
  on('.k-lane', T(tl, 's2'))
  on('.k-store', T(tl, 's2', 0.2))
  on('.k-buf', T(tl, 's2', 0.4))
  on('.k-crit', T(tl, 's2', 0.7))
  on('.k-gate', T(tl, 's2', 1.1))
  on('.k-grad', T(tl, 's2', 1.4))
  on('.k-up', T(tl, 's2', 1.7))
  tl.addLabel('s3')
  // click 4: evaluation mode
  tl.to(q('.train'), { opacity: 0.12, duration: 0.5 }, 's3')
  tl.to(q('.lock'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.4, ease: 'back.out(2)' }, T(tl, 's3', 0.3))
  tl.to(q('.eval-note'), { opacity: 1, duration: 0.4 }, T(tl, 's3', 0.4))
  tl.to(q('.k-bel .nb-rect'), { attr: { 'stroke-width': 5 }, duration: 0.25, yoyo: true, repeat: 3 }, T(tl, 's3', 0.5))
  tl.to(q('.roles > div'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, T(tl, 's3', 0.8))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.k'), { opacity: 0.14 })
    gsap.set(q('.lock'), { opacity: 0, scale: 0.4, transformOrigin: '50% 50%' })
    gsap.set(q('.eval-note'), { opacity: 0 })
    gsap.set(q('.roles > div'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-arch">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <text x="56" y="16" font-size="13" font-weight="700" letter-spacing="1.3" :fill="C.red">EVERY VISIT · TRAINING AND EVALUATION</text>

      <!-- decision path -->
      <g class="k k-hist"><NodeBox :x="56" :y="R.y" :w="150" :h="R.h" tone="gray" title="Measured" :lines="['history: labs,', 'scans, doses']" :title-size="18" :line-size="14" /></g>
      <g class="k k-hb">
        <Arrow :x1="210" :y1="R.y + 36" :x2="250" :y2="R.y + 22" :color="C.ink2" :width="2.5" />
        <Arrow :x1="210" :y1="R.y + 70" :x2="250" :y2="R.y + 84" :color="C.ink2" :width="2.5" />
      </g>
      <g class="k k-bel"><NodeBox :x="254" :y="R.y - 8" :w="210" :h="58" tone="red" title="Bayesian filter" :lines="[`→ ${TRAIN.belief_features} belief features`]" :title-size="17" :line-size="14" /></g>
      <g class="k k-base"><NodeBox :x="254" :y="R.y + 60" :w="210" :h="52" tone="gray" :title="`${TRAIN.base_features} measured features`" :title-size="16" /></g>
      <g class="k k-cat">
        <Arrow :x1="468" :y1="R.y + 21" :x2="502" :y2="R.y + 46" :color="C.ink2" :width="2.5" />
        <Arrow :x1="468" :y1="R.y + 86" :x2="502" :y2="R.y + 60" :color="C.ink2" :width="2.5" />
        <circle cx="526" :cy="R.y + 52" r="22" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
        <text x="526" :y="R.y + 58" text-anchor="middle" font-size="16" font-weight="700" class="t-ink">{{ TRAIN.policy_inputs }}</text>
        <Arrow :x1="550" :y1="R.y + 52" :x2="576" :y2="R.y + 52" :color="C.ink2" :width="2.5" />
      </g>
      <g class="k k-act"><NodeBox :x="580" :y="R.y" :w="170" :h="R.h" tone="red" title="TD3 actor μφ" :lines="[`${TRAIN.policy_inputs} → ${H.hidden_sizes.join(' → ')} → 1`, 'deterministic']" :title-size="18" :line-size="14" /></g>
      <g class="lock"><circle cx="742" :cy="R.y + 4" r="17" fill="#fff" :stroke="C.ink" stroke-width="2" /><Icons kind="lock" :x="742" :y="R.y + 4" :s="0.8" :color="C.ink" /></g>
      <g class="k k-req">
        <Arrow :x1="754" :y1="R.y + 52" :x2="796" :y2="R.y + 52" :color="C.gold" :width="3.5" />
        <text x="775" :y="R.y + 40" text-anchor="middle" font-size="12.5" font-weight="700" :fill="C.gold">request</text>
      </g>
      <g class="k k-prot"><NodeBox :x="800" :y="R.y" :w="160" :h="R.h" tone="gray" title="Protocol" :lines="[`ANC < ${E.anc_hold_threshold}: hold`, `< ${E.min_administered_dose} mg/m²: hold`]" :title-size="18" :line-size="14" /></g>
      <g class="k k-adm">
        <Arrow :x1="964" :y1="R.y + 52" :x2="1006" :y2="R.y + 52" :color="C.ink2" :width="3" />
        <text x="985" :y="R.y + 40" text-anchor="middle" font-size="12.5" font-weight="700" class="t-ink">given</text>
      </g>
      <g class="k k-env"><NodeBox :x="1010" :y="R.y" :w="214" :h="R.h" tone="hidden" title="Simulated patient" :lines="[`${E.cycle_days} days after a dose`, `${E.hold_days} days after a hold`]" :title-size="18" :line-size="14" /></g>
      <g class="k k-loop">
        <path :d="`M1117,${R.y + R.h + 4} V${R.y + R.h + 40} H131 V${R.y + R.h + 12}`" fill="none" :stroke="C.ink2" stroke-width="2.5" />
        <path :d="`M131,${R.y + R.h + 4} l-6,11 h12 Z`" :fill="C.ink2" />
        <text x="470" :y="R.y + R.h + 34" text-anchor="middle" font-size="14" class="t-ink halo">new labs and scans at the next visit</text>
      </g>

      <!-- training-only path -->
      <g class="train">
        <g class="k k-lane">
          <rect x="40" :y="LANE.y" width="1200" :height="LANE.h" rx="18" fill="#FAFAFB" :stroke="C.gray" stroke-width="2" stroke-dasharray="8 7" />
          <text x="60" :y="LANE.y + 24" font-size="13" font-weight="700" letter-spacing="1.3" class="t-ink">TRAINING ONLY</text>
        </g>
        <g class="k k-store">
          <path :d="`M300,${R.y + R.h + 40} V${LANE.y + 44}`" fill="none" :stroke="C.ink2" stroke-width="2.5" stroke-dasharray="6 5" />
          <path :d="`M300,${LANE.y + 50} l-6,-11 h12 Z`" :fill="C.ink2" />
          <text x="310" :y="LANE.y - 14" font-size="13">store transition</text>
        </g>
        <g class="k k-buf"><NodeBox :x="70" :y="LANE.y + 52" :w="240" :h="92" tone="gray" title="Replay buffer" :lines="['(o, a, r_T, c, past days, o′)', `${H.buffer_size.toLocaleString('en-US')} transitions`]" :title-size="17" :line-size="13.5" /></g>
        <g class="k k-crit">
          <Arrow :x1="314" :y1="LANE.y + 98" :x2="360" :y2="LANE.y + 70" :color="C.ink2" :width="2.5" />
          <Arrow :x1="314" :y1="LANE.y + 98" :x2="360" :y2="LANE.y + 150" :color="C.ink2" :width="2.5" />
          <Arrow :x1="190" :y1="LANE.y + 148" :x2="360" :y2="LANE.y + 226" :bend="16" :color="C.ink2" :width="2.5" />
          <NodeBox :x="364" :y="LANE.y + 38" :w="250" :h="66" tone="ink" title="Twin tumor critics" :lines="['Q_T1, Q_T2 · min target']" :title-size="16" :line-size="13.5" />
          <NodeBox :x="364" :y="LANE.y + 116" :w="250" :h="66" tone="red" title="Twin toxicity critics" :lines="['Q_C1, Q_C2 · max target']" :title-size="16" :line-size="13.5" />
          <NodeBox :x="364" :y="LANE.y + 194" :w="250" :h="62" tone="gray" title="Past-toxicity estimator P̂" :lines="['fit to true days so far']" :title-size="16" :line-size="13.5" />
          <NodeBox :x="1080" :y="LANE.y + 38" :w="140" :h="66" tone="gray" title="Target nets" :lines="[`τ = ${H.tau}`]" :title-size="15" :line-size="13.5" />
        </g>
        <g class="k k-gate">
          <Arrow :x1="618" :y1="LANE.y + 150" :x2="668" :y2="LANE.y + 150" :color="C.red" :width="2.5" />
          <Arrow :x1="618" :y1="LANE.y + 225" :x2="668" :y2="LANE.y + 168" :color="C.ink2" :width="2.5" />
          <Arrow :x1="618" :y1="LANE.y + 71" :x2="668" :y2="LANE.y + 132" :color="C.ink" :width="2.5" />
          <NodeBox :x="672" :y="LANE.y + 110" :w="190" :h="80" tone="red" title="Lexicographic gate" :lines="['P̂ + max Q_C > B ?']" :title-size="16" :line-size="14" />
        </g>
        <g class="k k-grad">
          <Arrow :x1="866" :y1="LANE.y + 150" :x2="910" :y2="LANE.y + 150" :color="C.red" :width="2.5" />
          <NodeBox :x="914" :y="LANE.y + 110" :w="190" :h="80" tone="ink" title="Selected gradient" :lines="['descend Q_C1 or', 'ascend Q_T1']" :title-size="16" :line-size="14" />
        </g>
        <g class="k k-up">
          <path :d="`M1009,${LANE.y + 106} C1009,${R.y + R.h + 70} 700,${R.y + R.h + 70} 680,${R.y + R.h + 8}`" fill="none" :stroke="C.red" stroke-width="3" />
          <path :d="`M680,${R.y + R.h + 2} l-6,13 l12,-1 Z`" :fill="C.red" />
          <text x="1018" :y="LANE.y + 80" font-size="13" font-weight="700" :fill="C.redDark">actor update,</text>
          <text x="1018" :y="LANE.y + 96" font-size="13" font-weight="700" :fill="C.redDark">every {{ H.policy_delay }}nd step</text>
        </g>
      </g>
      <g class="eval-note">
        <text x="640" :y="LANE.y + 132" text-anchor="middle" font-size="22" font-weight="700" class="t-ink">At evaluation: actor weights frozen, no critics, no gate</text>
        <text x="640" :y="LANE.y + 160" text-anchor="middle" font-size="18" :fill="C.red" font-weight="700">The Bayesian belief still updates at every visit</text>
      </g>
    </svg>

    <div class="roles">
      <div><b class="red">Bayesian filter:</b> patient-specific context</div>
      <div><b class="red">Lexicographic gate:</b> what the actor learns to prioritize</div>
      <div><b class="red">TD3:</b> learns and executes the continuous policy</div>
    </div>
  </div>
</template>

<style scoped>
.s-arch { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.roles { position: absolute; left: 56px; right: 56px; top: 508px; display: grid; grid-template-columns: 1fr 1.2fr 1.1fr; gap: 18px; }
.roles > div { font-size: 16px; color: var(--ink); }
</style>
