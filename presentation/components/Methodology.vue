<script setup lang="ts">
// Slide 15: the S22 protocol (docs/research/bayes_lex_specification.md §5-10, pre-registered at a10a823; freeze manifest
// f119145). Numbers from data/research.json (method, training, s22.cohort). Start: the five stage names.
// Click 1: what each stage did. Click 2: the benchmarks. Click 3: the two outcome metrics. Click 4: fairness.
import { ref } from 'vue'
import { gsap } from 'gsap'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { METHOD, S22, TRAIN, int, pct } from '../data'

const root = ref<HTMLElement>()
const tex = (s: string) => katex.renderToString(s, { throwOnError: true, output: 'html' })
const TC = tex(String.raw`\mathrm{TC} = -\ln\!\big(\mathrm{SLD}_{189} / \mathrm{SLD}_{0}\big)`)
const RL = METHOD.rule
const STAGES = [
  { n: '1', t: 'Train', d: [`${int(TRAIN.training_patients)} patients × ${TRAIN.anc_models} models`, 'noise mixture: clean to high', `${int(TRAIN.episodes_per_run)} episodes × ${TRAIN.seeds} seeds`] },
  { n: '2', t: 'Select', d: [`every ${METHOD.td3.eval_every_episodes} episodes`, `${METHOD.selection.patients} validation patients × 4`, 'rule fixed in advance'] },
  { n: '3', t: 'Freeze', d: ['checkpoints, rules, code', 'hashed in a manifest', 'before the test draw'] },
  { n: '4', t: 'Test once', d: [`${S22.cohort.patients} new patients × ${S22.cohort.anc_models} = ${S22.cohort.configurations}`, 'medium noise', 'identical for every method'] },
  { n: '5', t: 'Compare', d: ['paired, matched toxicity', 'bootstrap + seed-level t', 'Bonferroni m = 4'] },
]
const SX = (i: number) => 56 + i * 236
const shrink025 = pct(1 - Math.exp(-0.25))

useSteps(root, (tl, q) => {
  tl.to(q('.st .d'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.18 }, 's0')
  tl.to(q('.st .num'), { backgroundColor: C.red, color: '#fff', duration: 0.3, stagger: 0.18 }, 's0')
  tl.addLabel('s1')
  tl.to(q('.bm > div'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, 's1')
  tl.addLabel('s2')
  tl.to(q('.mt > div'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.3 }, 's2')
  tl.addLabel('s3')
  tl.to(q('.fair'), { opacity: 1, y: 0, duration: 0.45 }, 's3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.st .d, .bm > div, .mt > div, .fair'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-meth">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <g v-for="i in [0, 1, 2, 3]" :key="i">
        <path :d="`M${SX(i) + 214},64 h18`" :stroke="C.ink2" stroke-width="2.5" />
        <path :d="`M${SX(i) + 234},64 l-9,-6 v12 Z`" :fill="C.ink2" />
      </g>
    </svg>
    <div v-for="(s, i) in STAGES" :key="s.t" class="st" :style="{ left: `${SX(i)}px` }">
      <div class="hd"><span class="num">{{ s.n }}</span>{{ s.t }}</div>
      <div class="d"><div v-for="l in s.d" :key="l">{{ l }}</div></div>
    </div>

    <div class="bm">
      <div>
        <div class="b-h">Optimized dosing rule</div>
        <div class="b-t">ANC titration tuned on training patients: start {{ RL.start }} mg/m²; −{{ RL.down }} after any count below 0.5; +{{ RL.up }} if all counts ≥ {{ RL.theta }}; floor {{ RL.floor }}</div>
      </div>
      <div>
        <div class="b-h">Dense rule frontier</div>
        <div class="b-t">{{ METHOD.frontier.grid_rules }} rules tuned on training patients; the best tumor control at each toxicity level ({{ METHOD.frontier.points_medium }} points): the matched-toxicity yardstick</div>
      </div>
      <div>
        <div class="b-h">Published approaches</div>
        <div class="b-t">Adapted to our simulator in a separate study with a separate cohort (S21, slide 18)</div>
      </div>
    </div>

    <div class="mt">
      <div class="m-tc">
        <div class="m-h">Tumor control <span class="eq" v-html="TC" /></div>
        <div class="m-t">From the true sum of lesion diameters. 0 = no change; 0.25 ≈ {{ shrink025 }} smaller. A log ratio, <b>not a percentage or a survival probability</b>.</div>
      </div>
      <div class="m-dsn">
        <div class="m-h">Toxicity: severe-neutropenia days</div>
        <div class="m-t">Time with true ANC below {{ METHOD.env.severe_anc }} × 10⁹/L over {{ METHOD.env.evaluation_day }} days (6-hour resolution). Over budget: more than {{ METHOD.lex.budget_days }} days.</div>
      </div>
    </div>
    <div class="fair">
      <b>Fair by construction:</b> every method sees the same {{ S22.cohort.configurations }} patient-model configurations and the same noise draws.
      <b>One asymmetry:</b> the Bayesian methods also use the simulator's structure and a population prior.
    </div>
  </div>
</template>

<style scoped>
.s-meth { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.st { position: absolute; top: 40px; width: 214px; }
.hd { display: flex; align-items: center; gap: 10px; font-size: 21px; font-weight: 700; color: var(--ink); }
.st .num { display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 30px; border-radius: 50%; background: var(--gray-light); color: var(--ink); font-size: 16px; }
.d { margin-top: 10px; border-left: 3px solid var(--gray-light); padding-left: 10px; font-size: 15.5px; line-height: 1.35; color: var(--ink); }
.bm { position: absolute; left: 56px; right: 56px; top: 188px; display: grid; grid-template-columns: 1.2fr 1.2fr 1fr; gap: 26px; }
.b-h { font-size: 18px; font-weight: 700; color: var(--ink); }
.b-t { font-size: 15px; line-height: 1.32; color: var(--ink2); margin-top: 3px; }
.mt { position: absolute; left: 56px; right: 56px; top: 300px; display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }
.mt > div { border-left: 5px solid var(--red); padding-left: 14px; }
.m-dsn { border-color: var(--blue) !important; }
.m-h { font-size: 19px; font-weight: 700; color: var(--ink); display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
.m-h .eq { font-size: 19px; font-weight: 400; }
.m-t { font-size: 15.5px; line-height: 1.35; color: var(--ink2); margin-top: 4px; }
.m-t b { color: var(--ink); }
.fair { position: absolute; left: 56px; right: 56px; top: 440px; font-size: 17px; line-height: 1.4; color: var(--ink); background: var(--gray-light); border-radius: 12px; padding: 12px 18px; }
</style>
