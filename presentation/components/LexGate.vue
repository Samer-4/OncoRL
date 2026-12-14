<script setup lang="ts">
// Slide 12: the lexicographic actor objective as implemented in AncFirstLearner._actor_step (arm 'lex'); the source
// lines are checked by scripts/build-data.mjs (method.lex.learner_lines_verified). Two example states are
// ILLUSTRATIVE numbers. Click 1: a state below the budget: the actor follows the tumor critic. Click 2: a state whose
// predicted total exceeds B: it follows the toxicity critic. Click 3: the update rule. Click 4: the comparison with
// scalar (Lagrangian) weighting, and what the gate is not.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linear } from '../utils/geom'
import { METHOD } from '../data'

const root = ref<HTMLElement>()
const B = METHOD.lex.budget_days
const tex = (s: string, d = false) => katex.renderToString(s, { throwOnError: true, output: 'html', displayMode: d })
const EQ_G = tex(String.raw`g(s) = \mathbb 1\Big[\,\hat P(s) + \max_{i=1,2} Q_{C,i}\big(s, \mu_\phi(s)\big) > B\,\Big]`)
const EQ_L = tex(String.raw`L(\phi) = \mathbb E_s\Big[\, g(s)\,\frac{Q_{C,1}(s,\mu_\phi(s))}{\sigma_C} \;-\; \big(1-g(s)\big)\,\frac{Q_{T,1}(s,\mu_\phi(s))}{\sigma_T} \,\Big]`)
const X = linear(0, 16, 72, 600)
const BAR = { y: 92, h: 40 }
const st = reactive({ p: 0, q: 0, on: 0 })
const over = computed(() => st.p + st.q > B + 1e-9)
const tumorOn = computed(() => st.on > 0.5 && !over.value)
const toxOn = computed(() => st.on > 0.5 && over.value)

useSteps(root, (tl, q) => {
  // click 1: below the budget
  tl.to(st, { p: 2, duration: 0.6, ease: 'power2.out' }, T(tl, 's0', 0.1))
  tl.to(st, { q: 4.5, duration: 0.7, ease: 'power2.out' }, T(tl, 's0', 0.7))
  tl.to(q('.lab-p, .lab-q'), { opacity: 1, duration: 0.35, stagger: 0.4 }, T(tl, 's0', 0.4))
  tl.to(st, { on: 1, duration: 0.01 }, T(tl, 's0', 1.5))
  tl.addLabel('s1')
  // click 2: over the budget (a later state of a susceptible patient)
  tl.to(st, { p: 6, duration: 0.8, ease: 'power2.inOut' }, T(tl, 's1', 0.1))
  tl.to(st, { q: 5.5, duration: 0.8, ease: 'power2.inOut' }, T(tl, 's1', 0.5))
  tl.addLabel('s2')
  // click 3: the update rule
  tl.to(q('.eqs'), { opacity: 1, y: 0, duration: 0.5 }, 's2')
  tl.addLabel('s3')
  // click 4: comparison and caveats
  tl.to(q('.cmp > div'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.3 }, 's3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.lab-p, .lab-q'), { opacity: 0 })
    gsap.set(q('.eqs, .cmp > div'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-lex">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <text x="56" y="22" font-size="18" font-weight="700" class="t-ink">Predicted total severe days for this patient</text>
      <text x="56" y="44" font-size="14">estimated at a training state s, for the dose the actor would choose</text>
      <!-- axis -->
      <line :x1="X(0)" :x2="X(16)" :y1="BAR.y + BAR.h + 10" :y2="BAR.y + BAR.h + 10" :stroke="C.ink2" stroke-width="1.5" />
      <g v-for="d in [0, 2, 4, 6, 8, 10, 12, 14, 16]" :key="d">
        <line :x1="X(d)" :x2="X(d)" :y1="BAR.y + BAR.h + 10" :y2="BAR.y + BAR.h + 15" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="X(d)" :y="BAR.y + BAR.h + 31" text-anchor="middle" font-size="13" class="num">{{ d }}</text>
      </g>
      <text :x="X(16)" :y="BAR.y + BAR.h + 50" text-anchor="end" font-size="13">days</text>
      <rect :x="X(0)" :y="BAR.y" :width="X(16) - X(0)" :height="BAR.h" rx="6" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
      <!-- the two parts -->
      <rect :x="X(0)" :y="BAR.y" :width="Math.max(0, X(st.p) - X(0))" :height="BAR.h" rx="6" :fill="C.ink2" />
      <rect :x="X(st.p)" :y="BAR.y" :width="Math.max(0, X(st.p + st.q) - X(st.p))" :height="BAR.h" :fill="over ? C.red : C.redLight" :stroke="C.red" stroke-width="2" />
      <g class="lab-p">
        <text :x="X(0)" :y="BAR.y - 10" font-size="15" font-weight="700" class="t-ink">P̂(s): severe days so far (estimated)</text>
      </g>
      <g class="lab-q">
        <text :x="X(st.p + st.q) + 8" :y="BAR.y + 26" font-size="15" font-weight="700" :fill="C.redDark" class="halo">+ max(Q<tspan baseline-shift="sub" font-size="11">C1</tspan>, Q<tspan baseline-shift="sub" font-size="11">C2</tspan>): future</text>
      </g>
      <!-- budget -->
      <line :x1="X(B)" :x2="X(B)" :y1="BAR.y - 32" :y2="BAR.y + BAR.h + 10" :stroke="C.red" stroke-width="3.5" />
      <text :x="X(B) + 6" :y="BAR.y - 18" font-size="15" font-weight="700" :fill="C.red">B = {{ B }} days</text>

      <!-- the gate and its two branches -->
      <g :opacity="st.on > 0.5 ? 1 : 0.35">
        <path d="M660,112 L700,82 L740,112 L700,142 Z" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
        <text x="700" y="118" text-anchor="middle" font-size="16" font-weight="700" class="t-ink">&gt; B ?</text>
        <path d="M740,112 C770,112 770,56 796,56" fill="none" :stroke="tumorOn ? C.ink : C.grayLight" stroke-width="3" />
        <path d="M740,112 C770,112 770,170 796,170" fill="none" :stroke="toxOn ? C.red : C.grayLight" stroke-width="3" />
        <text x="752" y="72" font-size="13" font-weight="700" class="t-ink">no</text>
        <text x="750" y="160" font-size="13" font-weight="700" :fill="C.red">yes</text>
      </g>
      <g>
        <rect x="800" y="16" width="424" height="80" rx="14" :fill="tumorOn ? '#fff' : '#fff'" :stroke="tumorOn ? C.ink : C.grayLight" :stroke-width="tumorOn ? 3.5 : 2" />
        <text x="820" y="48" font-size="19" font-weight="700" :fill="tumorOn ? C.ink : C.gray">Improve tumor control</text>
        <text x="820" y="74" font-size="15" :fill="tumorOn ? C.ink2 : C.gray">actor ascends the tumor critic Q<tspan baseline-shift="sub" font-size="11">T1</tspan></text>
      </g>
      <g>
        <rect x="800" y="130" width="424" height="80" rx="14" :fill="toxOn ? C.redLight : '#fff'" :stroke="toxOn ? C.red : C.grayLight" :stroke-width="toxOn ? 3.5 : 2" />
        <text x="820" y="162" font-size="19" font-weight="700" :fill="toxOn ? C.redDark : C.gray">Reduce predicted toxicity</text>
        <text x="820" y="188" font-size="15" :fill="toxOn ? C.ink2 : C.gray">actor descends the toxicity critic Q<tspan baseline-shift="sub" font-size="11">C1</tspan></text>
      </g>
    </svg>

    <div class="eqs">
      <div class="eq" v-html="EQ_G" />
      <div class="eq" v-html="EQ_L" />
      <div class="eq-n">σ<sub>C</sub>, σ<sub>T</sub>: running means of |∂Q/∂a| (rate {{ METHOD.lex.lex_scale_rate }}), so both gradients have a comparable scale. Never both objectives in one state.</div>
    </div>
    <div class="cmp">
      <div class="c-lag">
        <div class="c-h">Scalar weighting (our standard TD3 baselines)</div>
        <div class="c-t">Maximize r<sub>T</sub> − λ·c with one global λ, tuned so the population average stays within {{ B }} days: every patient gets the same price on toxicity.</div>
      </div>
      <div class="c-lex">
        <div class="c-h red">Lexicographic (ours)</div>
        <div class="c-t">Per state: toxicity first whenever this patient's predicted total exceeds B; otherwise tumor control only.</div>
      </div>
      <div class="c-cav">
        <div class="c-h">What it is not</div>
        <div class="c-t">A training objective only: no gate runs at evaluation. B is a research budget, not a clinical standard. No guarantee of staying within it, and no formal lexicographic optimality.</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.s-lex { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.eqs { position: absolute; left: 56px; right: 56px; top: 232px; display: flex; flex-direction: column; align-items: center; gap: 2px; }
.eq { font-size: 21px; color: var(--ink); white-space: nowrap; }
.eq-n { font-size: 14.5px; color: var(--ink2); margin-top: 4px; }
.cmp { position: absolute; left: 56px; right: 56px; top: 400px; display: grid; grid-template-columns: 1fr 1fr 1.1fr; gap: 24px; }
.cmp > div { border-left: 4px solid var(--gray-light); padding-left: 12px; }
.cmp .c-lex { border-color: var(--red); }
.cmp .c-cav { border-color: var(--ink); }
.c-h { font-size: 17px; font-weight: 700; color: var(--ink); }
.c-h.red { color: var(--red); }
.c-t { font-size: 15px; line-height: 1.32; color: var(--ink2); margin-top: 3px; }
</style>
