<script setup lang="ts">
// Slide 19: limitations and future work (docs/research/bayes_lex_report.md §10-11, docs/limitations.md). Numbers from
// data/research.json. Start: the three column headers (gray). Clicks 1 to 3: one column each. Click 4: the conclusion.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { METHOD, S22, contrast, score, signed } from '../data'

const root = ref<HTMLElement>()
const H1 = contrast('BLX-LXn')
const COLS = [
  {
    k: 'c1', h: 'Clinical validity', items: [
      'Published models coupled by us: numerically verified, <b>not clinically validated</b>',
      'No real patients and no real outcomes',
      'Not modeled: G-CSF, fever and infection, hospitalization, mortality',
      'One drug, one cancer setting',
    ],
  },
  {
    k: 'c2', h: 'Algorithmic limitations', items: [
      `Lower absolute tumor control than the optimized rule (${score(S22.arms.BLX.tc, 3)} vs ${score(S22.arms.RULE.tc, 3)})`,
      `Bayesian gain at matched toxicity unproven (${signed(H1.point, 3)}, ${H1.decision})`,
      `Particle diversity collapses: about ${METHOD.filter.distinct_final} distinct particles by the end (no rejuvenation)`,
      'No formal guarantee of staying within the toxicity budget',
      `${S22.cohort.seeds} seeds per method: wide seed-level intervals`,
    ],
  },
  {
    k: 'c3', h: 'Future research', items: [
      'Move the tumor-control vs toxicity <b>frontier</b>, not just the operating point',
      'Better beliefs: larger prior, rejuvenation, the belief inside the gate',
      'Compare constrained and risk-sensitive RL methods',
      'Calibrate and validate the simulator against clinical data',
      'Model supportive care and more physiology',
    ],
  },
]

useSteps(root, (tl, q) => {
  ;['c1', 'c2', 'c3'].forEach((k, i) => {
    tl.to(q(`.${k} .ch`), { color: '#1D1D1F', duration: 0.35 }, `s${i}`)
    tl.to(q(`.${k} li`), { opacity: 1, y: 0, duration: 0.35, stagger: 0.12 }, tl.labels[`s${i}`] + 0.2)
    tl.addLabel(`s${i + 1}`)
  })
  tl.to(q('.concl'), { opacity: 1, y: 0, duration: 0.5 }, 's3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('li, .concl'), { opacity: 0, y: 10 })
    gsap.set(q('.ch'), { color: '#8C9196' })
  },
})
</script>

<template>
  <div ref="root" class="s-lim">
    <div class="cols">
      <div v-for="c in COLS" :key="c.k" class="col" :class="c.k">
        <div class="ch">{{ c.h }}</div>
        <ul><li v-for="(it, i) in c.items" :key="i" v-html="it" /></ul>
      </div>
    </div>
    <div class="concl">
      In simulation, a toxicity-first agent with patient-specific beliefs roughly halved severe-neutropenia days relative to a
      strong dosing rule, at lower tumor control. <span>Beating tuned rules at matched toxicity remains the open problem.</span>
    </div>
  </div>
</template>

<style scoped>
.s-lim { position: absolute; inset: 0; }
.cols { position: absolute; left: 56px; right: 56px; top: 4px; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 34px; }
.ch { font-size: 22px; font-weight: 700; color: var(--ink); border-bottom: 4px solid var(--gray-light); padding-bottom: 6px; margin-bottom: 10px; }
.c1 .ch { border-color: var(--ink2); }
.c2 .ch { border-color: var(--red); }
.c3 .ch { border-color: var(--gold); }
ul { margin: 0; padding: 0 0 0 18px; }
li { font-size: 18px; line-height: 1.32; color: var(--ink); margin-bottom: 12px; }
.c1 li::marker { color: var(--ink2); }
.c2 li::marker { color: var(--red); }
.c3 li::marker { color: var(--gold); }
li :deep(b) { color: var(--ink); }
.concl { position: absolute; left: 56px; right: 56px; top: 410px; font-size: 22px; line-height: 1.3; font-weight: 700; color: var(--ink); border-left: 6px solid var(--red); padding-left: 18px; }
.concl span { color: var(--red); }
</style>
