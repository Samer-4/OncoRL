<script setup lang="ts">
// Slide 11: three takeaways, then the invitation to the live demo (the existing public Space; real screenshot
// captured by scripts/capture-demo.mjs; QR code generated and decoded by scripts/make-qr.mjs).
// Click 1: the demo card replaces the agent and patient illustration.
import { ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { blobPath, range } from '../utils/geom'
import { DEMO } from '../data'
import AgentFigure from './shared/AgentFigure.vue'
import Icons from './shared/Icons.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()
const shortUrl = DEMO.space_url.replace(/^https:\/\//, '')

useSteps(root, (tl, q) => {
  tl.to(q('.pair'), { opacity: 0, duration: 0.4 }, 's0')
  tl.to(q('.invite'), { opacity: 1, y: 0, duration: 0.6, ease: 'power3.out' }, 's0+=0.3')
  tl.to(q('.shot'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.6, ease: 'power2.out' }, 's0+=0.45')
  tl.to(q('.qr-box, .cta-row'), { opacity: 1, duration: 0.4 }, 's0+=0.8')
  tl.addLabel('s1')
}, {
  init: (q) => {
    gsap.set(q('.invite'), { opacity: 0, y: 14 })
    gsap.set(q('.shot'), { opacity: 0, scale: 0.96 })
    gsap.set(q('.qr-box, .cta-row'), { opacity: 0 })
  },
})
</script>

<template>
  <div ref="root" class="s11">
    <!-- three takeaways -->
    <div class="tk" style="top: 8px;">
      <svg width="120" height="96" viewBox="0 0 120 96">
        <PatientFigure :x="36" :y="14" :s="0.22" :capsule="false" :seed="7" />
        <Icons kind="blood" :x="94" :y="32" :s="0.6" /><Icons kind="scan" :x="94" :y="74" :s="0.55" />
      </svg>
      <div class="tk-t">Understand individual patients.</div>
    </div>
    <div class="tk" style="top: 136px;">
      <svg width="120" height="96" viewBox="0 0 120 96">
        <g v-for="i in range(6)" :key="i" :transform="`translate(${18 + (i % 3) * 26},${34 + Math.floor(i / 3) * 26})`">
          <circle r="10.5" :fill="C.blue" /><circle cx="-4" cy="1.5" r="2.6" fill="#fff" /><circle cx="0" cy="-3" r="2.6" fill="#fff" /><circle cx="4" cy="1.5" r="2.6" fill="#fff" />
        </g>
        <Icons kind="shield" :x="100" :y="48" :s="1" />
      </svg>
      <div class="tk-t">Reduce treatment toxicity.</div>
    </div>
    <div class="tk" style="top: 264px;">
      <svg width="120" height="96" viewBox="0 0 120 96">
        <!-- a tumor shrinking inside its former outline -->
        <g transform="translate(60,50)">
          <path :d="blobPath(38, 5)" fill="none" :stroke="C.gray" stroke-width="2.5" stroke-dasharray="6 5" />
          <path :d="blobPath(19, 5)" :fill="C.red" :stroke="C.redDark" stroke-width="2" />
        </g>
      </svg>
      <div class="tk-t">Improve tumor control. <span class="nx">Next goal</span></div>
    </div>
    <div class="closing">A research contribution in simulation, not a clinical product.</div>

    <!-- the familiar pair (before the click) -->
    <svg class="pair" viewBox="0 0 640 552" width="640" height="552">
      <AgentFigure :x="150" :y="262" :s="0.92" label="Dosing agent" />
      <PatientFigure :x="470" :y="98" :s="0.88" :seed="7" label="Virtual patient" />
      <path d="M244,222 Q330,130 414,196" fill="none" :stroke="C.gold" stroke-width="4" stroke-linecap="round" />
      <path d="M424,206 l-16,-2 l8,-13 Z" :fill="C.gold" />
      <path d="M414,326 Q330,412 244,302" fill="none" :stroke="C.ink2" stroke-width="3" stroke-dasharray="7 6" />
      <path d="M234,293 l16,1 l-7,13 Z" :fill="C.ink2" />
    </svg>

    <!-- demo invitation (click 1) -->
    <div class="invite">
      <div class="inv-k">Interactive demo</div>
      <div class="inv-t">Our trained agents, treating the same virtual patient</div>
    </div>
    <div class="shot">
      <div class="bar"><i /><i /><i /><span>{{ DEMO.app_url.replace(/^https:\/\//, '') }}</span></div>
      <img src="/demo-screenshot.jpg" alt="Screenshot of the live OncoRL demo: patient P02 treated by Bayesian LexTD3, LexTD3 and the optimized dosing rule">
    </div>
    <div class="qr-box">
      <img class="qr" src="/qr-demo.svg" alt="QR code linking to the OncoRL demo on Hugging Face">
      <div class="qr-s">Scan to open</div>
    </div>
    <div class="cta-row">
      <a class="cta" :href="DEMO.space_url" target="_blank" rel="noopener">Open interactive demo ↗</a>
      <span class="url">{{ shortUrl }}</span>
    </div>
  </div>
</template>

<style scoped>
.s11 { position: absolute; inset: 0; }
.tk { position: absolute; left: 56px; width: 560px; display: flex; align-items: center; gap: 22px; }
.tk svg { display: block; overflow: visible; flex: none; }
.tk-t { font-size: 30px; line-height: 1.15; font-weight: 700; color: var(--ink); }
.nx { display: inline-block; font-size: 15px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--red); border: 2px solid var(--red); border-radius: 6px; padding: 3px 8px 2px; vertical-align: 5px; margin-left: 6px; }
.closing { position: absolute; left: 56px; top: 420px; width: 520px; font-size: 21px; line-height: 1.3; color: var(--ink2); border-left: 5px solid var(--red); padding-left: 16px; }
.pair { position: absolute; left: 620px; top: 0; overflow: visible; }
.invite { position: absolute; left: 640px; top: 4px; width: 584px; }
.inv-k { font-size: 15px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--red); }
.inv-t { font-size: 28px; line-height: 1.15; font-weight: 700; color: var(--ink); margin-top: 6px; }
.shot {
  position: absolute; left: 640px; top: 104px; width: 412px; border-radius: 12px; overflow: hidden;
  border: 1.5px solid var(--gray-light); box-shadow: 0 8px 28px rgba(29, 29, 31, 0.10); background: #fff;
}
.shot .bar { height: 24px; display: flex; align-items: center; gap: 6px; padding: 0 10px; background: #F6F6F7; border-bottom: 1px solid var(--gray-light); }
.shot .bar i { width: 8px; height: 8px; border-radius: 50%; background: #D7D8DB; display: inline-block; }
.shot .bar span { font-size: 11px; color: var(--ink2); margin-left: 8px; white-space: nowrap; }
.shot img { display: block; width: 100%; }
.qr-box { position: absolute; left: 1072px; top: 104px; width: 156px; text-align: center; }
.qr { width: 156px; height: 156px; display: block; }
.qr-s { font-size: 15px; color: var(--ink2); margin-top: 4px; }
.cta-row { position: absolute; left: 640px; top: 404px; width: 584px; display: flex; flex-direction: column; align-items: flex-start; gap: 10px; }
.cta {
  display: inline-block; background: var(--red); color: #fff !important; font-size: 22px; font-weight: 700;
  padding: 13px 24px; border-radius: 30px; border: none; white-space: nowrap;
}
.cta:hover { background: var(--red-dark); }
.url { font-size: 15px; color: var(--ink2); white-space: nowrap; }
</style>
