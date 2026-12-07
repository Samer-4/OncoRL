<script setup lang="ts">
// Slide 7: three takeaways in the deck's visual language, then the invitation to the live demo (the existing public
// Space; real screenshot captured by scripts/capture-demo.mjs; QR code generated and decoded by scripts/make-qr.mjs).
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { blobPath, range } from '../utils/geom'
import { DEMO, HEAD } from '../data'
import PatientFigure from './shared/PatientFigure.vue'
import Icons from './shared/Icons.vue'

const root = ref<HTMLElement>()
const shortUrl = DEMO.space_url.replace(/^https:\/\//, '')
const repoShort = DEMO.repo_url.replace(/^https:\/\//, '')

useSteps(root, (tl, q) => {
  for (let k = 0; k < 3; k++) {
    tl.to(q(`.tk-${k}`), { opacity: 1, y: 0, duration: 0.55, ease: 'power3.out' }, `s${k}`)
    tl.addLabel(`s${k + 1}`)
  }
  tl.to(q('.invite'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, 's3')
  tl.to(q('.shot'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.6, ease: 'power2.out' }, 's3+=0.15')
  tl.to(q('.qr'), { opacity: 1, duration: 0.4 }, 's3+=0.5')
  tl.addLabel('s4')
}, {
  init: (q) => {
    gsap.set(q('.tk-0, .tk-1, .tk-2'), { opacity: 0, y: 14 })
    gsap.set(q('.invite'), { opacity: 0, y: 16 })
    gsap.set(q('.shot'), { opacity: 0, scale: 0.96 })
    gsap.set(q('.qr'), { opacity: 0 })
  },
})
</script>

<template>
  <div ref="root" class="s7">
    <!-- three takeaways -->
    <div class="tk tk-0" style="left: 56px;">
      <svg width="120" height="92" viewBox="0 0 120 92">
        <PatientFigure :x="34" :y="12" :s="0.22" :capsule="false" :seed="7" />
        <Icons kind="blood" :x="92" :y="30" :s="0.6" /><Icons kind="scan" :x="92" :y="72" :s="0.55" />
      </svg>
      <div class="tk-t">Understand the patient.</div>
      <div class="tk-s">Our agent adapts dosing using each patient's own observations.</div>
    </div>
    <div class="tk tk-1" style="left: 448px;">
      <svg width="120" height="92" viewBox="0 0 120 92">
        <g v-for="i in range(6)" :key="i" :transform="`translate(${18 + (i % 3) * 26},${30 + Math.floor(i / 3) * 26})`">
          <circle r="10.5" :fill="C.blue" /><circle cx="-4" cy="1.5" r="2.6" fill="#fff" /><circle cx="0" cy="-3" r="2.6" fill="#fff" /><circle cx="4" cy="1.5" r="2.6" fill="#fff" />
        </g>
        <Icons kind="shield" :x="98" :y="44" :s="1" />
      </svg>
      <div class="tk-t">Reduce treatment toxicity.</div>
      <div class="tk-s"><b class="red">{{ HEAD.dsnReduction }}</b> fewer severe-neutropenia days than the optimized rule, in simulation.</div>
    </div>
    <div class="tk tk-2" style="left: 840px;">
      <svg width="120" height="92" viewBox="0 0 120 92">
        <path d="M60,20 L60,80 M40,84 h40" :stroke="C.ink2" stroke-width="3" />
        <line x1="16" y1="34" x2="104" y2="34" :stroke="C.ink2" stroke-width="3" />
        <g transform="translate(22,52)"><path :d="blobPath(11, 5)" :fill="C.red" /></g>
        <g transform="translate(98,52)"><circle r="10.5" :fill="C.blue" /><circle cx="-4" cy="1.5" r="2.6" fill="#fff" /><circle cx="0" cy="-3" r="2.6" fill="#fff" /><circle cx="4" cy="1.5" r="2.6" fill="#fff" /></g>
        <path d="M22,34 v8 M98,34 v8" :stroke="C.ink2" stroke-width="2" />
        <path d="M60,16 v-10" :stroke="C.red" stroke-width="3" stroke-dasharray="4 3" /><path d="M60,0 l-6,9 h12 Z" :fill="C.red" />
      </svg>
      <div class="tk-t">Improve the therapeutic balance.</div>
      <div class="tk-s">Next: keep these toxicity benefits while improving tumor control.</div>
    </div>

    <!-- demo invitation -->
    <div class="shot">
      <div class="bar"><i /><i /><i /><span>{{ DEMO.app_url.replace(/^https:\/\//, '') }}</span></div>
      <img src="/demo-screenshot.jpg" alt="Screenshot of the live OncoRL demo: patient P02 treated by Bayesian LexTD3, LexTD3 and the optimized dosing rule">
    </div>
    <div class="invite">
      <div class="inv-k">Interactive demo · OncoRL</div>
      <div class="inv-t">See the same patient treated by different strategies.</div>
      <div class="inv-row">
        <div>
          <a class="cta" :href="DEMO.space_url" target="_blank" rel="noopener">Open interactive demo ↗</a>
          <div class="url">{{ shortUrl }}</div>
          <div class="repo">Code and reports: {{ repoShort }}</div>
        </div>
        <img class="qr" src="/qr-demo.svg" alt="QR code linking to the OncoRL demo on Hugging Face">
      </div>
    </div>
  </div>
</template>

<style scoped>
.s7 { position: absolute; inset: 0; }
.tk { position: absolute; top: 0; width: 384px; }
.tk svg { display: block; overflow: visible; }
.tk-t { font-size: 22px; font-weight: 700; color: var(--ink); margin-top: 10px; }
.tk-s { font-size: 18px; line-height: 1.32; color: var(--ink2); margin-top: 4px; }
.shot {
  position: absolute; left: 56px; top: 226px; width: 480px; border-radius: 12px; overflow: hidden;
  border: 1.5px solid var(--gray-light); box-shadow: 0 8px 28px rgba(29, 29, 31, 0.10); background: #fff;
}
.shot .bar { height: 26px; display: flex; align-items: center; gap: 6px; padding: 0 10px; background: #F6F6F7; border-bottom: 1px solid var(--gray-light); }
.shot .bar i { width: 9px; height: 9px; border-radius: 50%; background: #D7D8DB; display: inline-block; }
.shot .bar span { font-size: 11.5px; color: var(--ink2); margin-left: 8px; }
.shot img { display: block; width: 100%; }
.invite { position: absolute; left: 600px; top: 236px; width: 624px; }
.inv-k { font-size: 15px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--red); }
.inv-t { font-size: 34px; line-height: 1.12; font-weight: 700; color: var(--ink); margin-top: 8px; }
.inv-row { display: flex; align-items: center; justify-content: space-between; margin-top: 26px; gap: 20px; }
.cta {
  display: inline-block; background: var(--red); color: #fff !important; font-size: 21px; font-weight: 700;
  padding: 12px 22px; border-radius: 28px; border: none;
}
.cta:hover { background: var(--red-dark); }
.url { font-size: 14px; color: var(--ink2); margin-top: 14px; white-space: nowrap; }
.repo { font-size: 14px; color: var(--gray); margin-top: 6px; }
.qr { width: 172px; height: 172px; flex: none; }
</style>
