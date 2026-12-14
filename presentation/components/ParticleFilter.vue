<script setup lang="ts">
// Slide 10: the particle filter's mechanism (ILLUSTRATION with toy particles; the arithmetic is the filter's own:
// predictions from executed doses, log-normal likelihood with sd 0.20 on ln ANC, normalised weights). The real
// filter: 1000 particles = 250 training patients x 4 neutrophil models (data/research.json method.filter).
// Click 1: the population prior. Click 2: a dose is given; every candidate predicts its neutrophil course.
// Click 3: measured counts arrive; candidates far from them lose likelihood. Click 4: reweighting gives the posterior.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { T } from '../composables/motion'
import { C } from '../theme/tokens'
import { linear, rng } from '../utils/geom'
import { METHOD, int } from '../data'
import Arrow from './shared/Arrow.vue'

const root = ref<HTMLElement>()
const F = METHOD.filter
const N = 40
const r = rng(11)
const mix = (a: string, b: string, t: number) => {
  const p = (h: string) => [1, 3, 5].map(i => Number.parseInt(h.slice(i, i + 2), 16))
  const A = p(a); const B = p(b)
  return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(',')})`
}
const bump = (t: number) => (t <= 0 ? 0 : (t / 9) * Math.exp(1 - t / 9))
const PARTS = Array.from({ length: N }, (_, j) => {
  const s = Math.min(1, Math.max(0, j / (N - 1) + (r() - 0.5) * 0.03))
  return { j, s, base: 3.2 + 1.6 * r(), jy: r(), color: mix(C.blue, C.red, s) }
})
const ancOf = (p: { s: number; base: number }, t: number) => Math.max(0.08, p.base * (1 - (0.25 + 0.72 * p.s) * bump(t)))
// the (hidden) true patient and four measured counts (baseline + days 7, 14, 21), with fixed noise draws
const TRUE = { s: 0.74, base: 4.0 }
const DAYS = [0, 7, 14, 21]
const Z = [0.25, 0.45, -0.35, 0.2]
const MEAS = DAYS.map((d, k) => ({ d, v: ancOf(TRUE, d) * Math.exp(F.sig_anc * Z[k]) }))
const loglik = PARTS.map(p => MEAS.reduce((s, m) => s - 0.5 * ((Math.log(m.v) - Math.log(ancOf(p, m.d))) / F.sig_anc) ** 2, 0))
const mx = Math.max(...loglik)
const lik = loglik.map(l => Math.exp(l - mx))
const W = lik.map(l => l / lik.reduce((a, b) => a + b, 0))
const wmax = Math.max(...W)

// panels
const PA = { x0: 70, x1: 360, y: 262 }
const PC = { x0: 930, x1: 1220, y: 262 }
const sx = (P: { x0: number; x1: number }, s: number) => P.x0 + s * (P.x1 - P.x0)
const sy = (p: { jy: number }) => PA.y - 26 - p.jy * 120
const CH = { x0: 470, x1: 840, y0: 312, y1: 96 }
const X = linear(0, 21, CH.x0, CH.x1)
const Y = linear(0, 5.4, CH.y0, CH.y1)
const ts = Array.from({ length: 43 }, (_, i) => i / 2)
const curve = (p: { s: number; base: number }) => ts.map((t, i) => `${i ? 'L' : 'M'}${X(t).toFixed(1)},${Y(ancOf(p, t)).toFixed(1)}`).join('')
const st = reactive({ k: 0, post: 0 })
const lineOp = (j: number) => 0.5 * (1 - st.k) + st.k * (0.04 + 0.9 * lik[j])
const dotR = (j: number) => 6 * (1 - st.post) + st.post * (2 + 13 * Math.sqrt(W[j] / wmax))
const shown = computed(() => Math.round(st.k * MEAS.length + 1e-6))

useSteps(root, (tl, q) => {
  // click 1: prior
  tl.to(q('.pa-h'), { opacity: 1, y: 0, duration: 0.4 }, 's0')
  tl.to(q('.pa-dot'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.3, stagger: { each: 0.02, from: 'random' } }, T(tl, 's0', 0.2))
  tl.to(q('.pa-ax'), { opacity: 1, duration: 0.4 }, T(tl, 's0', 0.6))
  tl.addLabel('s1')
  // click 2: dose and predictions
  tl.to(q('.ab'), { opacity: 1, duration: 0.3 }, 's1')
  tl.to(q('.ch-ax, .pb-h'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's1', 0.2))
  tl.to(q('.dose'), { opacity: 1, duration: 0.3 }, T(tl, 's1', 0.5))
  tl.to(q('.fan path'), { strokeDashoffset: 0, duration: 1.2, ease: 'power1.inOut', stagger: 0.012 }, T(tl, 's1', 0.7))
  tl.addLabel('s2')
  // click 3: measurements arrive, likelihood
  tl.to(st, { k: 1, duration: 1.6, ease: 'none' }, T(tl, 's2', 0.2))
  tl.to(q('.lik-note'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's2', 1.4))
  tl.addLabel('s3')
  // click 4: posterior
  tl.to(q('.bc'), { opacity: 1, duration: 0.3 }, 's3')
  tl.to(q('.pc-h'), { opacity: 1, y: 0, duration: 0.4 }, T(tl, 's3', 0.1))
  tl.to(q('.pc-dot, .pc-ax'), { opacity: 1, duration: 0.3 }, T(tl, 's3', 0.2))
  tl.to(st, { post: 1, duration: 1.0, ease: 'power2.inOut' }, T(tl, 's3', 0.5))
  tl.to(q('.bayes'), { opacity: 1, y: 0, duration: 0.45 }, T(tl, 's3', 1.2))
  tl.to(q('.notes > div'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.15 }, T(tl, 's3', 1.4))
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.pa-h, .pb-h, .pc-h, .lik-note, .bayes, .notes > div'), { opacity: 0, y: 10 })
    gsap.set(q('.pa-dot'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.pa-ax, .ch-ax, .dose, .ab, .bc, .pc-dot, .pc-ax'), { opacity: 0 })
    gsap.set(q('.fan path'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
  },
})
</script>

<template>
  <div ref="root" class="s-pf">
    <div class="question">How can the agent understand a patient whose biological parameters are hidden?</div>
    <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
      <!-- A: prior -->
      <g class="pa-ax">
        <line :x1="PA.x0" :x2="PA.x1" :y1="PA.y" :y2="PA.y" :stroke="C.ink2" stroke-width="2" />
        <text :x="PA.x0" :y="PA.y + 22" font-size="14">less sensitive</text>
        <text :x="PA.x1" :y="PA.y + 22" font-size="14" text-anchor="end">more sensitive</text>
        <text :x="(PA.x0 + PA.x1) / 2" :y="PA.y + 44" font-size="14" text-anchor="middle" class="t-ink">neutrophil sensitivity to the drug</text>
      </g>
      <circle v-for="p in PARTS" :key="`a${p.j}`" class="pa-dot" :cx="sx(PA, p.s)" :cy="sy(p)" r="6" :fill="p.color" />

      <!-- A -> B -->
      <g class="ab"><Arrow :x1="372" :y1="170" :x2="452" :y2="170" :color="C.ink2" :width="3" /></g>

      <!-- B: predictions vs measurements -->
      <g class="ch-ax">
        <line :x1="CH.x0" :x2="CH.x1" :y1="CH.y0" :y2="CH.y0" :stroke="C.ink2" stroke-width="2" />
        <line :x1="CH.x0" :x2="CH.x0" :y1="CH.y0" :y2="CH.y1" :stroke="C.ink2" stroke-width="2" />
        <rect :x="CH.x0 + 1" :y="Y(0.5)" :width="CH.x1 - CH.x0" :height="CH.y0 - Y(0.5)" :fill="C.redLight" />
        <text v-for="d in DAYS" :key="`d${d}`" :x="X(d)" :y="CH.y0 + 20" text-anchor="middle" font-size="13" class="num">{{ d }}</text>
        <text :x="CH.x1" :y="CH.y0 + 38" text-anchor="end" font-size="14">day of the course</text>
        <text :x="CH.x1" :y="CH.y1 + 2" text-anchor="end" font-size="14" class="t-ink">neutrophils (ANC)</text>
      </g>
      <g class="dose">
        <path :d="`M${X(0)},${CH.y1 + 4} l-9,-14 h18 Z`" :fill="C.gold" />
        <text :x="X(0) + 14" :y="CH.y1 + 2" font-size="14" font-weight="700" :fill="C.gold">executed dose</text>
      </g>
      <g class="fan">
        <path v-for="p in PARTS" :key="`c${p.j}`" :d="curve(p)" pathLength="1" fill="none" :stroke="p.color" stroke-width="2" :stroke-opacity="lineOp(p.j)" />
      </g>
      <g v-for="(m, k) in MEAS" :key="`m${k}`" :opacity="k < shown ? 1 : 0">
        <line :x1="X(m.d)" :x2="X(m.d)" :y1="Y(m.v * Math.exp(F.sig_anc))" :y2="Y(m.v * Math.exp(-F.sig_anc))" :stroke="C.ink" stroke-width="2" />
        <circle :cx="X(m.d)" :cy="Y(m.v)" r="7" fill="#fff" :stroke="C.ink" stroke-width="3" />
      </g>
      <g class="lik-note">
        <text :x="CH.x0" :y="CH.y0 + 58" font-size="15" font-weight="700" class="t-ink">○ measured counts (noisy)</text>
        <text :x="CH.x0" :y="CH.y0 + 77" font-size="14">candidates far from them become unlikely</text>
      </g>

      <!-- B -> C -->
      <g class="bc"><Arrow :x1="852" :y1="170" :x2="922" :y2="170" :color="C.ink2" :width="3" /></g>

      <!-- C: posterior -->
      <g class="pc-ax">
        <line :x1="PC.x0" :x2="PC.x1" :y1="PC.y" :y2="PC.y" :stroke="C.ink2" stroke-width="2" />
        <text :x="PC.x0" :y="PC.y + 22" font-size="14">less sensitive</text>
        <text :x="PC.x1" :y="PC.y + 22" font-size="14" text-anchor="end">more sensitive</text>
      </g>
      <circle v-for="p in PARTS" :key="`p${p.j}`" class="pc-dot" :cx="sx(PC, p.s)" :cy="sy(p)" :r="dotR(p.j)" :fill="p.color" :fill-opacity="0.85" />
    </svg>

    <div class="hd pa-h" style="left: 56px;"><b>1 · Prior</b><span>{{ int(F.particles) }} candidate profiles: {{ F.prior_patients }} training patients × 4 neutrophil models</span></div>
    <div class="hd pb-h" style="left: 470px; width: 380px;"><b>2 · Predict and compare</b><span>each candidate simulates the executed dose</span></div>
    <div class="hd pc-h" style="left: 930px; width: 294px;"><b>3 · Posterior</b><span>weights updated; plausible candidates grow</span></div>
    <div class="bayes">posterior <span class="op">∝</span> likelihood <span class="op">×</span> prior</div>

    <div class="notes">
      <div><b>Propagate</b> every candidate through the doses actually given (exact simulator replica)</div>
      <div><b>Weight</b> by a log-normal likelihood: σ {{ F.sig_anc }} on ln ANC, {{ F.sig_scan }} on ln scan size</div>
      <div><b>Resample</b> when the effective sample size falls below M/2; no rejuvenation</div>
      <div><b>Estimates, not identification:</b> no network is trained and true parameters stay hidden</div>
    </div>
  </div>
</template>

<style scoped>
.s-pf { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.question { position: absolute; left: 56px; top: -8px; font-size: 19px; color: var(--ink2); }
.hd { position: absolute; top: 22px; width: 320px; }
.hd b { display: block; font-size: 20px; color: var(--ink); }
.hd span { display: block; font-size: 14.5px; line-height: 1.3; color: var(--ink2); margin-top: 2px; }
.bayes { position: absolute; left: 930px; top: 300px; font-size: 18px; font-weight: 700; color: var(--red); white-space: nowrap; }
.bayes .op { color: var(--ink2); margin: 0 4px; }
.notes { position: absolute; left: 56px; right: 56px; top: 438px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }
.notes > div { font-size: 14.5px; line-height: 1.32; color: var(--ink2); border-top: 3px solid var(--gray-light); padding-top: 6px; }
.notes b { color: var(--ink); }
</style>
