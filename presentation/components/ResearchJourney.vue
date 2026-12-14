<script setup lang="ts">
// Slide 8: how the architecture evolved, condensed from docs/research/index.md (each verdict is quoted or condensed
// from the study's own report; scripts/verify-data.mjs checks that every quoted number appears there).
// Start: the path with six stage names (faint). Clicks 1 to 3 reveal two stages each: why it was tried, what was found.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'

const root = ref<HTMLElement>()
const STAGES = [
  { name: 'Constrained TD3', ids: 'S2 to S4', why: 'A tumor-only reward is maximized by the maximum dose, so toxicity entered as a population constraint (Lagrangian).', found: 'Learned a policy, but did not beat a tuned dosing rule.' },
  { name: 'Multi-agent MATD3', ids: 'S3 to S8', why: 'Separate tumor and toxicity specialists, each with its own observations.', found: 'Every variant scored below single-agent TD3; coordination only caught up.' },
  { name: 'Critic diagnostics', ids: 'S9 to S14', why: 'An audit found the critics ranked dose changes at chance level.', found: 'A structured critic beat the original TD3 (+0.067), not the rule.' },
  { name: 'Lexicographic TD3', ids: 'S16 to S17', why: 'Put each patient\'s toxicity budget first, instead of a population average.', found: 'Noise-aware training made it robust; its multi-agent version scored lower (−0.035). Chosen as the foundation.' },
  { name: 'Screening and root cause', ids: 'S18 to S20', why: 'Would SAC, PPO or other multi-agent methods do better? Where is the headroom?', found: 'SAC and MASAC scored below LexTD3. The headroom is patient-level toxicity information.' },
  { name: 'Bayesian LexTD3', ids: 'S21 to S22', why: 'A particle filter halved the nadir-prediction error (1.02 to 0.51), but tree search did not exploit it.', found: 'Give LexTD3 the posterior as input: our final architecture.', final: true },
]
const X0 = 56; const DX = 196; const W = 180

useSteps(root, (tl, q) => {
  for (let k = 0; k < 3; k++) {
    const lab = `s${k}`
    for (const j of [2 * k, 2 * k + 1]) {
      const at = T(tl, lab, (j - 2 * k) * 0.45)
      tl.to(q(`.node-${j}`), { attr: { fill: STAGES[j].final ? C.red : C.ink, r: 11 }, duration: 0.35 }, at)
      if (j > 0)
        tl.to(q(`.seg-${j}`), { strokeDashoffset: 0, duration: 0.4, ease: 'none' }, at)
      tl.to(q(`.st-${j} .nm`), { color: STAGES[j].final ? C.red : C.ink, duration: 0.3 }, at)
      tl.to(q(`.st-${j} .body`), { opacity: 1, y: 0, duration: 0.45 }, at + 0.15)
    }
    if (k === 2)
      tl.to(q('.banner'), { opacity: 1, y: 0, duration: 0.5 }, T(tl, lab, 1.2))
    tl.addLabel(`s${k + 1}`)
  }
}, {
  init: (q) => {
    gsap.set(q('.st .body, .banner'), { opacity: 0, y: 10 })
    gsap.set(q('.seg'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.st .nm'), { color: C.gray })
  },
})
</script>

<template>
  <div ref="root" class="s-journey">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <line :x1="X0 + 12" :x2="X0 + 5 * DX + 12" y1="22" y2="22" :stroke="C.grayLight" stroke-width="4" stroke-linecap="round" />
      <line v-for="(s, j) in STAGES.slice(1)" :key="`g${j}`" :class="`seg seg-${j + 1}`" :x1="X0 + j * DX + 12" :x2="X0 + (j + 1) * DX + 12" y1="22" y2="22"
            pathLength="1" :stroke="C.ink" stroke-width="4" />
      <circle v-for="(s, j) in STAGES" :key="`n${j}`" :class="`node node-${j}`" :cx="X0 + j * DX + 12" cy="22" r="9" fill="#fff" :stroke="j === 5 ? C.red : C.gray" stroke-width="3" />
    </svg>
    <div v-for="(s, j) in STAGES" :key="s.name" class="st" :class="[`st-${j}`, { final: s.final }]" :style="{ left: `${X0 + j * DX}px`, width: `${W}px` }">
      <div class="nm">{{ s.name }}</div>
      <div class="body">
        <div class="ids">{{ s.ids }}</div>
        <div class="k">Why we tried it</div>
        <div class="tx">{{ s.why }}</div>
        <div class="k k2">What we found</div>
        <div class="tx found">{{ s.found }}</div>
      </div>
    </div>
    <div class="banner">
      From a population-average trade-off, to a patient-level toxicity priority, to patient-specific belief estimation.
      <span>23 documented studies (S0 to S22); the later studies pre-registered their analyses before seeing results.</span>
    </div>
  </div>
</template>

<style scoped>
.s-journey { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.st { position: absolute; top: 46px; }
.nm { font-size: 19px; line-height: 1.12; font-weight: 700; min-height: 44px; }
.ids { font-size: 13px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink2); margin-top: 4px; }
.k { font-size: 12.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink2); margin-top: 12px; }
.k2 { margin-top: 14px; }
.tx { font-size: 15px; line-height: 1.32; color: var(--ink); margin-top: 3px; }
.found { border-left: 3px solid var(--gray-light); padding-left: 8px; }
.final .found { border-color: var(--red); color: var(--red-dark); font-weight: 700; }
.banner { position: absolute; left: 56px; right: 56px; top: 428px; font-size: 21px; line-height: 1.3; font-weight: 700; color: var(--ink); border-left: 5px solid var(--red); padding-left: 16px; }
.banner span { display: block; font-size: 15px; font-weight: 400; color: var(--ink2); margin-top: 6px; }
</style>
