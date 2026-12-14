<script setup lang="ts">
// Slide 6: from one virtual patient to a population (illustration; the counts come from data/research.json).
// Click 1: three biological characteristics vary. Click 2: one patient becomes many, with different response profiles.
// Click 3: the actual cohorts: training (unique patients x models, episodes, seeds), validation, held-out test.
import { reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { range, rng } from '../utils/geom'
import { METHOD, S22, TRAIN, int } from '../data'
import MiniPatient from './shared/MiniPatient.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const P = { x: 640, y: 58, s: 1.0 }
const k = reactive({ drug: 0.5, tumor: 0.5, neut: 0.5 })
const TRAITS = [
  { key: 'drug', color: C.gold, text: ['How the body', 'processes the drug'], x: 96, y: 150 },
  { key: 'tumor', color: C.red, text: ['How strongly the', 'tumor responds'], x: 884, y: 110 },
  { key: 'neut', color: C.blue, text: ['How susceptible to', 'neutropenia'], x: 884, y: 290 },
] as const
const KW = 240 // knob track width

// the crowd: 3 rows x 12, deterministic variety; three highlighted response profiles in the bottom row
const COLS = 12; const ROWS = 3
const rand = rng(5)
const SPECIAL: Record<number, { tumor: number; cells: boolean[]; tag: [string, string] }> = {
  26: { tumor: 0.5, cells: [true, true, true, true], tag: ['Strong tumor response', 'low toxicity'] },
  30: { tumor: 0.5, cells: [false, true, false, false], tag: ['Strong tumor response', 'high toxicity'] },
  34: { tumor: 1.55, cells: [false, false, true, false], tag: ['Weak tumor response', 'high toxicity'] },
}
const CROWD = range(COLS * ROWS).map((i) => {
  const r = Math.floor(i / COLS); const c = i % COLS
  const base = { x: 156 + c * 88, y: 34 + r * 112, tumor: 0.5 + rand() * 1.05, cells: range(4).map(() => rand() > 0.3), haze: rand(), seed: 3 + i * 7, i }
  return SPECIAL[i] ? { ...base, ...SPECIAL[i], haze: 0.3 } : base
})

useSteps(root, (tl, q) => {
  const one = (s: string) => q(s)[0]
  // click 1: biology varies
  tl.to(q('.trait'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, 's0')
  const wiggle = (key: 'drug' | 'tumor' | 'neut', at: number, seq: number[]) => seq.forEach((v, j) => tl.to(k, { [key]: v, duration: 0.45, ease: 'sine.inOut' }, at + j * 0.45))
  wiggle('drug', T(tl, 's0', 0.4), [0.15, 0.9, 0.35])
  wiggle('tumor', T(tl, 's0', 0.65), [0.9, 0.2, 0.7])
  wiggle('neut', T(tl, 's0', 0.9), [0.2, 0.95, 0.4])
  ;[0.14, 0.02, 0.06].forEach((v, j) => tl.to(q('.big .pf-haze'), { opacity: v, duration: 0.45, ease: 'sine.inOut' }, T(tl, 's0', 0.4 + j * 0.45)))
  ;[1.4, 0.6, 1.1].forEach((v, j) => tl.to(one('.big .pf-tumor-shape'), { scale: v, transformOrigin: '50% 50%', duration: 0.45, ease: 'sine.inOut' }, T(tl, 's0', 0.65 + j * 0.45)))
  const cells = [2, 5, 9, 11].map(i => one(`.big .pf-cell[data-i="${i}"] .pf-live`))
  ;[0, 1, 0].forEach((v, j) => tl.to(cells, { opacity: v, scale: v ? 1 : 0, transformOrigin: '50% 50%', duration: 0.4 }, T(tl, 's0', 0.9 + j * 0.45)))
  tl.addLabel('s1')
  // click 2: one becomes many
  tl.to(q('.trait'), { opacity: 0, duration: 0.35 }, 's1')
  tl.to(q('.big'), { opacity: 0, scale: 0.35, svgOrigin: `${P.x} ${P.y + 200}`, duration: 0.6, ease: 'power2.in' }, 's1')
  tl.to(q('.mini'), { opacity: 1, scale: 1, svgOrigin: '0 40', duration: 0.45, ease: 'back.out(1.6)', stagger: { grid: [ROWS, COLS], from: 'center', amount: 0.9 } }, T(tl, 's1', 0.35))
  tl.to(q('.hl'), { opacity: 1, duration: 0.4, stagger: 0.25 }, T(tl, 's1', 1.5))
  tl.to(q('.tag'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.25 }, T(tl, 's1', 1.6))
  tl.to(q('.msg'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, T(tl, 's1', 2.4))
  tl.addLabel('s2')
  // click 3: who the agent learns from, who selects checkpoints, who it is tested on
  tl.to(q('.msg, .tag, .hl'), { opacity: 0, duration: 0.35 }, 's2')
  tl.to(q('.split > div'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.3 }, T(tl, 's2', 0.3))
  tl.to(q('.not'), { opacity: 1, duration: 0.4 }, T(tl, 's2', 1.4))
  tl.addLabel('s3')
}, {
  init: (q) => {
    gsap.set(q('.trait, .tag'), { opacity: 0, y: 10 })
    gsap.set(q('.mini'), { opacity: 0, scale: 0.3, svgOrigin: '0 40' })
    gsap.set(q('.hl'), { opacity: 0 })
    gsap.set(q('.msg, .split > div'), { opacity: 0, y: 14 })
    gsap.set(q('.not'), { opacity: 0 })
    gsap.set(q('.pf-tumor-shape'), { scale: 1, transformOrigin: '50% 50%' })
    gsap.set(q('.pf-live'), { scale: 1, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s06">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <g class="big"><PatientFigure :x="P.x" :y="P.y" :s="P.s" :seed="7" :tumor-x="44" label="Virtual patient" /></g>

      <!-- click 1: three characteristics, each with a moving dial -->
      <g v-for="t in TRAITS" :key="t.key" :transform="`translate(${t.x},${t.y})`"><g class="trait">
        <text x="0" y="0" font-size="23" font-weight="700" class="t-ink">{{ t.text[0] }}</text>
        <text x="0" y="28" font-size="23" font-weight="700" class="t-ink">{{ t.text[1] }}</text>
        <line x1="0" :x2="KW" y1="62" y2="62" :stroke="C.grayLight" stroke-width="10" stroke-linecap="round" />
        <line x1="0" :x2="KW * k[t.key]" y1="62" y2="62" :stroke="t.color" stroke-width="10" stroke-linecap="round" />
        <circle :cx="KW * k[t.key]" cy="62" r="13" :fill="t.color" stroke="#fff" stroke-width="4" />
      </g></g>

      <!-- click 2: the population -->
      <g v-for="m in CROWD" :key="m.i">
        <rect v-if="SPECIAL[m.i]" class="hl" :x="m.x - 40" :y="m.y - 22" width="80" height="124" rx="16" :fill="C.redLight" :stroke="C.red" stroke-width="2" />
        <MiniPatient :x="m.x" :y="m.y" :s="0.95" :tumor="m.tumor" :cells="m.cells" :seed="m.seed" :haze="m.haze" />
        <g v-if="SPECIAL[m.i]" class="tag">
          <text :x="m.x" :y="m.y + 128" text-anchor="middle" font-size="18" font-weight="700" class="t-ink">{{ SPECIAL[m.i].tag[0] }}</text>
          <text :x="m.x" :y="m.y + 150" text-anchor="middle" font-size="18" :fill="SPECIAL[m.i].tag[1] === 'low toxicity' ? C.blue : C.redDark" font-weight="700">{{ SPECIAL[m.i].tag[1] }}</text>
        </g>
      </g>
    </svg>

    <div class="msg">Different biology. Different treatment responses.</div>
    <div class="split">
      <div class="sp-train">
        <div class="sp-n num">{{ int(TRAIN.training_patients) }}</div>
        <div class="sp-t">unique training patients</div>
        <div class="sp-s">× {{ TRAIN.anc_models }} neutrophil models = {{ int(TRAIN.training_configurations) }} combinations · {{ int(TRAIN.episodes_per_run) }} episodes per run · {{ TRAIN.seeds }} seeds per method</div>
      </div>
      <div class="sp-val">
        <div class="sp-n num">{{ METHOD.selection.patients }}</div>
        <div class="sp-t">validation patients</div>
        <div class="sp-s">× 4 = {{ METHOD.selection.configurations }} configurations, used only to select checkpoints</div>
      </div>
      <div class="sp-test">
        <div class="sp-n num">{{ S22.cohort.patients }}</div>
        <div class="sp-t">held-out test patients</div>
        <div class="sp-s">× {{ S22.cohort.anc_models }} = {{ S22.cohort.configurations }} configurations, never seen in training, evaluated once</div>
      </div>
    </div>
    <div class="not">Episodes, seeds and neutrophil models are not additional patients.</div>
  </div>
</template>

<style scoped>
.s06 { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.msg { position: absolute; left: 0; right: 0; top: 452px; text-align: center; font-size: 32px; line-height: 1.12; font-weight: 700; color: var(--ink); }
.split { position: absolute; left: 56px; right: 56px; top: 372px; display: grid; grid-template-columns: 1.35fr 1fr 1.1fr; gap: 30px; }
.split > div { border-top: 5px solid var(--gray); padding-top: 6px; }
.split .sp-val { border-color: var(--gold); }
.split .sp-test { border-color: var(--red); }
.sp-n { font-size: 40px; line-height: 1; font-weight: 700; color: var(--ink); }
.sp-test .sp-n { color: var(--red); }
.sp-t { font-size: 19px; font-weight: 700; color: var(--ink); margin-top: 2px; }
.sp-s { font-size: 15px; line-height: 1.3; color: var(--ink2); margin-top: 3px; }
.not { position: absolute; left: 56px; right: 56px; top: 522px; font-size: 14.5px; color: var(--ink); font-weight: 700; }
</style>
