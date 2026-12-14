<script setup lang="ts">
// Slide 9: TD3 (Fujimoto et al. 2018) as our foundation, with the actual hyperparameters (data/research.json
// method.td3, parsed from configs/v2rl/pilot.yaml). Start: why TD3 fits dosing, over a faint skeleton.
// Click 1: acting and storing (actor, exploration noise, environment, replay buffer). Click 2: critic learning
// (minibatch, twin critics, target networks, clipped double-Q target with target-policy smoothing). Click 3: delayed
// actor update and soft target updates. Click 4: what our agent changes (two objective-specific critic pairs).
import { ref } from 'vue'
import { gsap } from 'gsap'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { METHOD } from '../data'
import Arrow from './shared/Arrow.vue'
import NodeBox from './shared/NodeBox.vue'

const root = ref<HTMLElement>()
const H = METHOD.td3
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html' })
const EQ_Y = tex(String.raw`y = r + \gamma \min_{i=1,2} Q'_i\big(o', \tilde a'\big)`)
const EQ_A = tex(String.raw`\tilde a' = \mathrm{clip}\big(\mu'(o') + \epsilon,\,-1,\,1\big)`)
const EQ_E = tex(String.raw`\epsilon \sim \mathrm{clip}\big(\mathcal N(0, ${H.policy_noise}^2),\,\pm ${H.noise_clip}\big)\ \text{(smoothing)}`)
const EQ_PI = tex(String.raw`\nabla_\phi J = \mathbb E\big[\nabla_a Q_1(o,a)\big|_{a=\mu_\phi(o)} \nabla_\phi \mu_\phi(o)\big]`)
const HYP = `MLP ${H.hidden_sizes.join('-')}, ReLU, tanh output · Adam ${H.actor_lr} · batch ${H.batch_size} · buffer ${H.buffer_size.toLocaleString('en-US')} · τ ${H.tau} · exploration σ ${H.exploration_noise} · policy delay ${H.policy_delay} · ${H.updates_per_step} updates per step · γ ${METHOD.env.gamma_per_cycle}`

useSteps(root, (tl, q) => {
  const on = (sel: string, at: number) => tl.to(q(sel), { opacity: 1, duration: 0.45, stagger: 0.1 }, at)
  // click 1: acting and storing
  tl.to(q('.why'), { opacity: 0.25, duration: 0.4 }, 's0')
  on('.p-act', T(tl, 's0', 0.1))
  on('.p-env', T(tl, 's0', 0.4))
  on('.p-ae', T(tl, 's0', 0.6))
  on('.p-buf', T(tl, 's0', 1.0))
  on('.p-eb', T(tl, 's0', 1.1))
  tl.addLabel('s1')
  // click 2: critics
  on('.p-bc', T(tl, 's1'))
  on('.p-crit', T(tl, 's1', 0.25))
  on('.p-tgt', T(tl, 's1', 0.5))
  on('.p-tb', T(tl, 's1', 0.7))
  on('.p-bell', T(tl, 's1', 0.9))
  on('.p-bc2', T(tl, 's1', 1.2))
  tl.addLabel('s2')
  // click 3: delayed actor update, soft target update
  on('.p-ca', T(tl, 's2'))
  on('.p-upd', T(tl, 's2', 0.25))
  on('.p-ua', T(tl, 's2', 0.6))
  on('.p-soft', T(tl, 's2', 0.9))
  tl.addLabel('s3')
  // click 4: our modification
  tl.to(q('.why'), { opacity: 0, duration: 0.3 }, 's3')
  tl.to(q('.ours'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, 's3', 0.3))
  tl.to(q('.hyp'), { opacity: 1, duration: 0.4 }, T(tl, 's3', 0.8))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.part'), { opacity: 0.16 })
    gsap.set(q('.ours'), { opacity: 0, y: 12 })
    gsap.set(q('.hyp'), { opacity: 0 })
  },
})
</script>

<template>
  <div ref="root" class="s-td3">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- left column: environment, actor, replay buffer -->
      <g class="part p-env"><NodeBox :x="56" :y="4" :w="240" :h="96" tone="hidden" title="Environment" :lines="['simulated patient', 'returns o′, r, c']" /></g>
      <g class="part p-act"><NodeBox :x="56" :y="176" :w="240" :h="112" tone="red" title="Actor μφ(o)" :lines="['deterministic policy', 'one continuous dose']" /></g>
      <g class="part p-ae">
        <Arrow :x1="176" :y1="170" :x2="176" :y2="106" :color="C.gold" :width="3.5" />
        <text x="190" y="136" font-size="15" font-weight="700" :fill="C.gold">a + ε</text>
        <text x="190" y="154" font-size="13">ε ~ N(0, {{ H.exploration_noise }}²)</text>
      </g>
      <g class="part p-buf"><NodeBox :x="56" :y="388" :w="240" :h="100" tone="gray" title="Replay buffer" :lines="['(o, a, r, c, o′)', `${H.buffer_size.toLocaleString('en-US')} transitions`]" /></g>
      <g class="part p-eb">
        <path d="M56,52 C24,52 24,438 50,438" fill="none" :stroke="C.ink2" stroke-width="2.5" stroke-dasharray="6 5" />
        <path d="M56,438 l-12,-6 v12 Z" :fill="C.ink2" />
        <text x="16" y="248" font-size="13" :transform="'rotate(-90 16 248)'" text-anchor="middle">store each transition</text>
      </g>

      <!-- center: Bellman target, twin critics, target networks, delayed actor update -->
      <g class="part p-bell"><rect x="370" y="4" width="400" height="126" rx="14" fill="#fff" :stroke="C.ink" stroke-width="2.5" /></g>
      <g class="part p-bc">
        <Arrow :x1="302" :y1="420" :x2="398" :y2="306" :bend="-20" :color="C.ink2" :width="3" />
        <text x="333" y="456" font-size="13" text-anchor="middle">minibatch</text>
        <text x="333" y="472" font-size="13" text-anchor="middle">of {{ H.batch_size }}</text>
      </g>
      <g class="part p-crit"><NodeBox :x="370" :y="200" :w="190" :h="100" tone="ink" title="Twin critics" :lines="['Q₁, Q₂: regress', 'to the same y']" /></g>
      <g class="part p-tgt"><NodeBox :x="580" :y="200" :w="190" :h="100" tone="gray" title="Target nets" :lines="['μ′, Q′₁, Q′₂', 'slowly updated']" /></g>
      <g class="part p-tb"><Arrow :x1="675" :y1="194" :x2="675" :y2="136" :color="C.ink2" :width="3" /></g>
      <g class="part p-bc2">
        <Arrow :x1="465" :y1="136" :x2="465" :y2="194" :color="C.ink" :width="3" />
        <text x="476" y="170" font-size="13">regress</text>
      </g>
      <g class="part p-ca">
        <Arrow :x1="465" :y1="306" :x2="465" :y2="376" :color="C.red" :width="3" />
        <text x="476" y="346" font-size="13" :fill="C.redDark" font-weight="700">∇ₐQ₁</text>
      </g>
      <g class="part p-upd"><rect x="370" y="382" width="400" height="106" rx="14" :fill="C.redLight" :stroke="C.red" stroke-width="2.5" /></g>
      <g class="part p-ua">
        <Arrow :x1="364" :y1="420" :x2="302" :y2="270" :bend="22" :color="C.red" :width="3.5" />
        <text x="318" y="318" font-size="13" :fill="C.redDark" font-weight="700" text-anchor="end">every</text>
        <text x="318" y="334" font-size="13" :fill="C.redDark" font-weight="700" text-anchor="end">{{ H.policy_delay }}nd step</text>
      </g>
      <g class="part p-soft">
        <text x="675" y="324" font-size="13.5" text-anchor="middle">soft update θ′ ← τθ + (1 − τ)θ′, τ = {{ H.tau }}</text>
      </g>
    </svg>

    <!-- KaTeX overlays inside the center boxes -->
    <div class="part p-bell eqbox" style="left: 370px; top: 4px; width: 400px; height: 126px;">
      <div class="eq-k">Clipped double-Q target</div>
      <div class="eq" v-html="EQ_Y" />
      <div class="eq small" v-html="EQ_A" />
      <div class="eq small" v-html="EQ_E" />
    </div>
    <div class="part p-upd eqbox" style="left: 370px; top: 382px; width: 400px; height: 106px;">
      <div class="eq-k red">Delayed deterministic policy gradient</div>
      <div class="eq" v-html="EQ_PI" />
    </div>

    <!-- right column: why TD3 (start), our modification (click 4) -->
    <div class="why">
      <div class="h">Why TD3 for dosing?</div>
      <ul>
        <li><b>Continuous dose</b> in [0, {{ METHOD.env.max_dose }}] mg/m²: no discretization, unlike DQN</li>
        <li><b>Deterministic policy:</b> reproducible held-out evaluation</li>
        <li><b>Off-policy replay</b> reuses expensive simulated episodes</li>
        <li><b>Twin critics</b> reduce value overestimation</li>
        <li>In our screening, <b>SAC, PPO and multi-agent variants</b> did not do better</li>
      </ul>
    </div>
    <div class="ours">
      <div class="h red">In our agent: two critic pairs</div>
      <div class="pair"><b>Tumor critics</b> Q<sub>T1</sub>, Q<sub>T2</sub> · target uses the <b>min</b>, as in TD3</div>
      <div class="pair"><b>Toxicity critics</b> Q<sub>C1</sub>, Q<sub>C2</sub> · target uses the <b>max</b>: pessimistic about future severe days</div>
      <div class="pair last">The actor follows <b>one</b> of them in each state: the lexicographic gate (slide 12), not a weighted sum</div>
    </div>
    <div class="hyp">{{ HYP }}</div>
  </div>
</template>

<style scoped>
.s-td3 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.eqbox { position: absolute; display: flex; flex-direction: column; justify-content: center; align-items: center; gap: 2px; }
.eq-k { font-size: 13px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink2); }
.eq-k.red { color: var(--red-dark); }
.eq { font-size: 18px; color: var(--ink); white-space: nowrap; }
.eq.small { font-size: 13.5px; }
.why, .ours { position: absolute; left: 872px; top: 0; width: 352px; }
.h { font-size: 21px; font-weight: 700; color: var(--ink); margin-bottom: 10px; }
.h.red { color: var(--red); }
.why ul { margin: 0; padding: 0 0 0 18px; }
.why li { font-size: 16px; line-height: 1.3; color: var(--ink); margin-bottom: 10px; }
.why li::marker { color: var(--red); }
.ours { top: 300px; }
.pair { font-size: 16px; line-height: 1.3; color: var(--ink); border-left: 4px solid var(--gray-light); padding-left: 10px; margin-bottom: 9px; }
.pair.last { border-color: var(--red); }
.hyp { position: absolute; left: 56px; right: 56px; top: 508px; font-size: 13.5px; color: var(--ink2); text-align: center; }
</style>
