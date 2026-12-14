<script setup lang="ts">
// Slide 16: the S22 2 x 2 factorial {standard TD3, lexicographic TD3} x {27 measured, + 16 belief features}, test cohort
// 12, medium noise. Every value from data/research.json (s22.arms, s22.contrasts, method.blx_vs_lxn); differences are
// computed here from those values. Click 1: the standard TD3 row. Click 2: the lexicographic row and the rule reference.
// Click 3: the two observed effects. Click 4: what can and cannot be concluded statistically.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { METHOD, S22, contrast, days, pct, score, signed } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()
const A = S22.arms
const CELLS = [
  { id: 'TD3n', r: 0, c: 0 }, { id: 'BTD3', r: 0, c: 1 },
  { id: 'LXn', r: 1, c: 0 }, { id: 'BLX', r: 1, c: 1 },
]
const G = { x0: 330, y0: 66, w: 262, h: 150, gx: 108, gy: 40 }
const cx = (c: number) => G.x0 + c * (G.w + G.gx)
const cy = (r: number) => G.y0 + r * (G.h + G.gy)
const lexEffect = (b: string, l: string) => `${signed(A[l].dsn - A[b].dsn, 1)} days`
const bayesEffect = (b: string, l: string) => `${signed(A[l].tc - A[b].tc, 3)} TC`
const H1 = contrast('BLX-LXn'); const H3 = contrast('BTD3-TD3n')
const ci = (c: any) => `[${signed(c.lo_adj, 3)}, ${signed(c.hi_adj, 3)}]`
const BV = METHOD.blx_vs_lxn

useSteps(root, (tl, q) => {
  tl.to(q('.cell-0, .cell-1'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, 's0')
  tl.addLabel('s1')
  tl.to(q('.cell-2, .cell-3'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, 's1')
  tl.to(q('.rule'), { opacity: 1, duration: 0.45 }, T(tl, 's1', 0.6))
  tl.addLabel('s2')
  tl.to(q('.fx-lex'), { opacity: 1, duration: 0.4, stagger: 0.2 }, 's2')
  tl.to(q('.fx-bay'), { opacity: 1, duration: 0.4, stagger: 0.2 }, T(tl, 's2', 0.7))
  tl.addLabel('s3')
  tl.to(q('.stat > div'), { opacity: 1, y: 0, duration: 0.45, stagger: 0.25 }, 's3')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.cell'), { opacity: 0, y: 10 })
    gsap.set(q('.rule, .fx-lex, .fx-bay'), { opacity: 0 })
    gsap.set(q('.stat > div'), { opacity: 0, y: 10 })
  },
})
</script>

<template>
  <div ref="root" class="s-abl">
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- lexicographic effect (down the columns) -->
      <g v-for="c in [0, 1]" :key="`l${c}`" class="fx-lex">
        <Arrow :x1="cx(c) + G.w - 30" :y1="cy(0) + G.h - 4" :x2="cx(c) + G.w - 30" :y2="cy(1) + 4" :color="C.red" :width="3.5" />
        <text :x="cx(c) + G.w - 42" :y="cy(0) + G.h + 26" text-anchor="end" font-size="14.5" font-weight="700" :fill="C.redDark" class="halo">lexicographic: {{ c === 0 ? lexEffect('TD3n', 'LXn') : lexEffect('BTD3', 'BLX') }}</text>
      </g>
      <!-- Bayesian effect (across the rows) -->
      <g v-for="r in [0, 1]" :key="`b${r}`" class="fx-bay">
        <Arrow :x1="cx(0) + G.w - 2" :y1="cy(r) + 30" :x2="cx(1) + 2" :y2="cy(r) + 30" :color="C.ink" :width="3" />
      </g>
    </svg>

    <div class="colh" :style="{ left: `${cx(0)}px`, width: `${G.w}px` }">27 measured features</div>
    <div class="colh red" :style="{ left: `${cx(1)}px`, width: `${G.w}px` }">+ 16 Bayesian belief features</div>
    <div class="rowh" :style="{ top: `${cy(0)}px`, height: `${G.h}px` }"><b>Standard TD3</b><span>scalar Lagrangian reward</span></div>
    <div class="rowh" :style="{ top: `${cy(1)}px`, height: `${G.h}px` }"><b class="red">Lexicographic TD3</b><span>toxicity first, then tumor</span></div>

    <div v-for="(cl, k) in CELLS" :key="cl.id" class="cell" :class="[`cell-${k}`, { ours: A[cl.id].ours }]"
         :style="{ left: `${cx(cl.c)}px`, top: `${cy(cl.r)}px`, width: `${G.w}px`, height: `${G.h}px` }">
      <div class="nm">{{ A[cl.id].label }}</div>
      <div class="mx"><span>Tumor control</span><b class="num">{{ score(A[cl.id].tc, 3) }}</b></div>
      <div class="mx"><span>Severe days</span><b class="num">{{ days(A[cl.id].dsn) }}</b></div>
      <div class="mx"><span>Over budget</span><b class="num">{{ pct(A[cl.id].viol, 2) }}</b></div>
    </div>
    <div v-for="r in [0, 1]" :key="`bt${r}`" class="fx-bay bay-lab" :style="{ left: `${cx(0) + G.w}px`, top: `${cy(r) + 42}px`, width: `${G.gx}px` }">
      Bayesian:<br>{{ r === 0 ? bayesEffect('TD3n', 'BTD3') : bayesEffect('LXn', 'BLX') }}
    </div>

    <div class="rule">
      <div class="nm">{{ A.RULE.label }}</div>
      <div class="sub">reference, outside the grid</div>
      <div class="mx"><span>Tumor control</span><b class="num">{{ score(A.RULE.tc, 3) }}</b></div>
      <div class="mx"><span>Severe days</span><b class="num">{{ days(A.RULE.dsn) }}</b></div>
      <div class="mx"><span>Over budget</span><b class="num">{{ pct(A.RULE.viol, 2) }}</b></div>
    </div>

    <div class="stat">
      <div><b>Observed:</b> the lexicographic objective cut severe days by more than half in both columns; Bayesian features raised raw tumor control in both rows, with {{ signed(BV.ddsn, 2) }} days for LexTD3.</div>
      <div><b>At matched toxicity (Bonferroni m = 4, adjusted intervals):</b> Bayesian LexTD3 − LexTD3 {{ signed(H1.point, 3) }} {{ ci(H1) }}, {{ H1.decision }}; Bayesian TD3 − TD3 {{ signed(H3.point, 3) }} {{ ci(H3) }}, {{ H3.decision }}. Observed differences do not establish causal superiority.</div>
    </div>
  </div>
</template>

<style scoped>
.s-abl { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.colh { position: absolute; top: 34px; text-align: center; font-size: 18px; font-weight: 700; color: var(--ink); }
.rowh { position: absolute; left: 56px; width: 250px; display: flex; flex-direction: column; justify-content: center; }
.rowh b { font-size: 20px; color: var(--ink); }
.rowh span { font-size: 15px; color: var(--ink2); margin-top: 2px; }
.cell, .rule { position: absolute; border: 2.5px solid var(--gray-light); border-radius: 16px; padding: 12px 18px; background: #fff; box-sizing: border-box; }
.cell.ours { border-color: var(--red); }
.nm { font-size: 18px; font-weight: 700; color: var(--ink); margin-bottom: 6px; }
.cell.ours .nm { color: var(--red); }
.mx { display: flex; justify-content: space-between; align-items: baseline; font-size: 15px; color: var(--ink2); line-height: 1.5; }
.mx b { font-size: 21px; color: var(--ink); }
.rule { left: 1010px; top: 140px; width: 214px; border-style: dashed; border-color: var(--gray); }
.rule .sub { font-size: 13px; color: var(--ink2); margin: -4px 0 6px; }
.bay-lab { position: absolute; font-size: 14px; line-height: 1.25; font-weight: 700; color: var(--ink); text-align: center; white-space: nowrap; }
.stat { position: absolute; left: 56px; right: 56px; top: 432px; display: grid; grid-template-columns: 1fr 1.25fr; gap: 26px; }
.stat > div { font-size: 15.5px; line-height: 1.35; color: var(--ink); border-left: 4px solid var(--gray-light); padding-left: 12px; }
.stat > div:last-child { border-color: var(--red); }
</style>
