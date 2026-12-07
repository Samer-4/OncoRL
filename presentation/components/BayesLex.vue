<script setup lang="ts">
// Slide 5: our contribution, in two ideas.
// Clicks 1-3 (Bayesian patient inference): left, an illustration of candidate response profiles narrowing as
// measurements arrive; right, the ACTUAL belief values Bayesian LexTD3 computed for the demo's default patient
// (P02, seed 0, Hansson 2010, medium noise; same numbers as the demo's belief panel).
// Click 4 (lexicographic learning): the toxicity-first priority used while training the actor.
// Click 5: the full pipeline and the name.
import { computed, reactive, ref } from 'vue'
import { gsap } from 'gsap'
import { useSteps } from '../composables/useSteps'
import { C } from '../theme/tokens'
import { linear, range, rng, smooth } from '../utils/geom'
import { DEMO, TRAIN, int } from '../data'
import Arrow from './shared/Arrow.vue'
import Icons from './shared/Icons.vue'
import PatientFigure from './shared/PatientFigure.vue'

const root = ref<HTMLElement>()

// ------------------------------------------------------------------ left: candidate profiles (illustration)
const PX = linear(0, 63, 112, 612)
const PY = linear(0, 1.15, 404, 92)
const curve = (t: number, d: number, m: number, b: number) => {
  let v = b
  for (let c = 0; c < 3; c++) v -= b * d * Math.exp(-(((t - 21 * c - m) / 3.4) ** 2) / 2)
  return Math.max(0.03, v)
}
const rand = rng(17)
const CANDS = range(34).map(() => ({ d: 0.18 + rand() * 0.8, m: 6 + rand() * 5, b: 0.88 + rand() * 0.24 }))
const TRUE = { d: 0.9, m: 8.2, b: 1.0 } // hidden profile that generates the illustrative measurements
const LAB_DAYS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63]
const LABS = LAB_DAYS.map((t, i) => ({ t, v: curve(t, TRUE.d, TRUE.m, TRUE.b) * (1 + 0.05 * Math.sin(3.1 * i + 1)) , step: t === 0 ? 1 : t <= 21 ? 2 : 3 }))
const ts = range(127).map(i => i / 2)
const candPaths = CANDS.map(c => smooth(ts.map(t => [PX(t), PY(curve(t, c.d, c.m, c.b))] as [number, number])))
function weights(step: number) {
  const seen = LABS.filter(l => l.step <= step)
  const w = CANDS.map(c => Math.exp(-seen.reduce((s, l) => s + ((curve(l.t, c.d, c.m, c.b) - l.v) / 0.13) ** 2, 0) / 2))
  const mx = Math.max(...w)
  return w.map(x => x / mx)
}
const OPAC = [1, 2, 3].map(s => weights(s).map(w => 0.07 + 0.88 * Math.sqrt(w)))

// ------------------------------------------------------------------ right: actual belief values (P02)
const EX = DEMO.belief_example
const SHOWN = EX.shown_days.map((d: number) => EX.visits.find((v: any) => Math.abs(v.day - d) < 1e-9))
const VISIT_TEXT = ['before treatment', 'after 1 course', 'after 3 courses + scan']
const b = reactive({ p: SHOWN[0].p_tolerant, s0: SHOWN[0].severe_ref[0], s1: SHOWN[0].severe_ref[1], s2: SHOWN[0].severe_ref[2], s3: SHOWN[0].severe_ref[3], dose: SHOWN[0].dose, k: 0 })
const BX = linear(0, 106, 760, 1180)
const BY = linear(0, 7, 398, 252)
const sev = computed(() => [b.s0, b.s1, b.s2, b.s3])
const pText = computed(() => (b.p * 100 < 0.5 ? '<1%' : `${Math.round(b.p * 100)}%`))
const P02 = DEMO.patients.P02

// ------------------------------------------------------------------ scene B gauge
const GX = linear(0, 20, 150, 640)

useSteps(root, (tl, q) => {
  const stateTo = (k: number, at: string | number) => {
    const v = SHOWN[k]
    tl.to(b, { p: v.p_tolerant, s0: v.severe_ref[0], s1: v.severe_ref[1], s2: v.severe_ref[2], s3: v.severe_ref[3], dose: v.dose, k, duration: 0.9, ease: 'power2.inOut' }, at)
    tl.to(q(`.chip-${k}`), { attr: { fill: C.red }, duration: 0.3 }, at)
    tl.to(q(`.chipt-${k}`), { attr: { fill: '#fff' }, duration: 0.3 }, at)
    if (k > 0) {
      tl.to(q(`.chip-${k - 1}`), { attr: { fill: C.grayLight }, duration: 0.3 }, at)
      tl.to(q(`.chipt-${k - 1}`), { attr: { fill: C.ink }, duration: 0.3 }, at)
    }
  }
  // click 1: before treatment
  tl.to(q('.cand'), { strokeDashoffset: 0, duration: 0.9, stagger: 0.012, ease: 'power1.out' }, 's0')
  tl.to(q('.lab-1'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.3 }, 's0+=0.6')
  tl.to(q('.right'), { opacity: 1, duration: 0.5 }, 's0+=0.3')
  stateTo(0, 's0+=0.3')
  tl.to(q('.cap-1'), { opacity: 1, duration: 0.4 }, 's0+=0.8')
  tl.addLabel('s1')
  // clicks 2 and 3: measurements arrive, implausible profiles fade, the belief updates
  for (const step of [2, 3]) {
    const at = tl.labels[`s${step - 1}`]
    tl.to(q(`.lab-${step}`), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.25, stagger: 0.12 }, at)
    if (step === 3) tl.to(q('.scan-mark'), { opacity: 1, duration: 0.3 }, at + 0.6)
    q('.cand').forEach((el, i) => tl.to(el, { opacity: OPAC[step - 1][i], attr: { stroke: OPAC[step - 1][i] > 0.5 ? C.blue : C.gray }, duration: 0.7 }, at + 0.5))
    stateTo(step - 1, at + 0.5)
    if (step === 3) tl.to(q('.truth'), { opacity: 1, duration: 0.5 }, at + 1.3)
    tl.addLabel(`s${step}`)
  }
  // click 4: lexicographic priority
  tl.to(q('.sceneA'), { opacity: 0, duration: 0.45 }, 's3')
  tl.to(q('.pill-2'), { opacity: 1, duration: 0.3 }, 's3')
  tl.to(q('.sceneB'), { opacity: 1, duration: 0.5 }, 's3+=0.35')
  tl.to(q('.mk-a'), { opacity: 1, duration: 0.3 }, 's3+=0.9')
  tl.to(q('.box-yes'), { attr: { 'stroke-width': 5 }, duration: 0.25, yoyo: true, repeat: 1 }, 's3+=1.0')
  tl.to(q('.link-a'), { opacity: 1, duration: 0.3 }, 's3+=1.0')
  tl.to(q('.mk-b'), { opacity: 1, duration: 0.3 }, 's3+=1.7')
  tl.to(q('.box-no'), { attr: { 'stroke-width': 5 }, duration: 0.25, yoyo: true, repeat: 1 }, 's3+=1.8')
  tl.to(q('.link-b'), { opacity: 1, duration: 0.3 }, 's3+=1.8')
  tl.to(q('.notes'), { opacity: 1, duration: 0.4, stagger: 0.2 }, 's3+=2.2')
  tl.addLabel('s4')
  // click 5: the combined architecture
  tl.to(q('.sceneB'), { opacity: 0, duration: 0.4 }, 's4')
  tl.to(q('.sceneC'), { opacity: 1, duration: 0.3 }, 's4+=0.35')
  tl.to(q('.node'), { opacity: 1, y: 0, duration: 0.4, stagger: 0.18 }, 's4+=0.4')
  tl.to(q('.flow .ar-line'), { strokeDashoffset: 0, duration: 0.3, stagger: 0.18 }, 's4+=0.6')
  tl.to(q('.flow .ar-head'), { opacity: 1, duration: 0.1, stagger: 0.18 }, 's4+=0.85')
  tl.to(q('.ret'), { opacity: 1, duration: 0.4 }, 's4+=1.5')
  tl.to(q('.name'), { opacity: 1, scale: 1, transformOrigin: '50% 50%', duration: 0.6, ease: 'back.out(1.4)' }, 's4+=1.7')
  tl.to(q('.specs'), { opacity: 1, duration: 0.4 }, 's4+=2.1')
  tl.addLabel('s5')
}, {
  init: (q) => {
    gsap.set(q('.cand'), { strokeDasharray: '1 2', strokeDashoffset: 1.01, opacity: 0.55 })
    gsap.set(q('.lab-1, .lab-2, .lab-3'), { opacity: 0, scale: 0.3, transformOrigin: '50% 50%' })
    gsap.set(q('.right, .cap-1, .scan-mark, .truth, .sceneB, .sceneC, .pill-2, .mk-a, .mk-b, .link-a, .link-b, .notes, .ret, .specs'), { opacity: 0 })
    gsap.set(q('.node'), { opacity: 0, y: 12 })
    gsap.set(q('.flow .ar-line'), { strokeDasharray: '1 2', strokeDashoffset: 1.01 })
    gsap.set(q('.flow .ar-head'), { opacity: 0 })
    gsap.set(q('.name'), { opacity: 0, scale: 0.9, transformOrigin: '50% 50%' })
  },
})
</script>

<template>
  <div ref="root" class="s5">
    <!-- two ideas -->
    <div class="pills">
      <span class="pill on">1 · Understand the patient</span>
      <span class="pill-wrap"><span class="pill">2 · Prioritize toxicity</span><span class="pill on pill-2">2 · Prioritize toxicity</span></span>
    </div>

    <!-- ================= scene A: Bayesian inference ================= -->
    <div class="sceneA">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <text x="112" y="70" font-size="20" font-weight="700" class="t-ink">What could this patient be like?</text>
        <rect :x="PX(0)" :y="PY(0.25)" :width="PX(63) - PX(0)" :height="404 - PY(0.25)" :fill="C.redLight" />
        <text :x="PX(63) - 4" y="398" text-anchor="end" font-size="13" :fill="C.redDark" font-weight="700">severe neutropenia</text>
        <line :x1="PX(0)" :x2="PX(63)" y1="404" y2="404" :stroke="C.ink2" stroke-width="1.5" />
        <line :x1="PX(0)" :x2="PX(0)" y1="404" y2="88" :stroke="C.ink2" stroke-width="1.5" />
        <text :x="PX(0) - 10" y="250" font-size="15" text-anchor="middle" :transform="`rotate(-90 ${PX(0) - 12} 250)`">neutrophil count</text>
        <g v-for="d in [0, 21, 42]" :key="d">
          <path :d="`M${PX(d)},404 l-7,12 h14 Z`" :fill="C.gold" />
          <text :x="PX(d)" y="434" text-anchor="middle" font-size="14">dose</text>
        </g>
        <text :x="PX(63)" y="434" text-anchor="end" font-size="14">day 63</text>
        <path v-for="(d, i) in candPaths" :key="i" class="cand" :d="d" pathLength="1" fill="none" :stroke="C.blue" stroke-width="2.2" />
        <g v-for="(l, i) in LABS" :key="`l${i}`" :class="`lab-${l.step}`">
          <circle :cx="PX(l.t)" :cy="PY(l.v)" r="7" fill="#fff" :stroke="C.ink" stroke-width="3" />
        </g>
        <g class="scan-mark">
          <Icons kind="scan" :x="PX(63) - 26" :y="118" :s="0.75" />
          <text :x="PX(63) - 52" y="124" text-anchor="end" font-size="14">tumor scan</text>
        </g>
        <g class="cap-1">
          <circle cx="124" cy="462" r="6" fill="#fff" :stroke="C.ink" stroke-width="3" />
          <text x="138" y="467" font-size="15" class="t-ink">blood test</text>
          <line x1="236" x2="262" y1="462" y2="462" :stroke="C.blue" stroke-width="2.5" />
          <text x="270" y="467" font-size="15" class="t-ink">a candidate way this patient could respond</text>
          <text x="112" y="490" font-size="14" font-style="italic">Illustration, not the agent's real particles.</text>
        </g>

        <!-- right: actual belief -->
        <g class="right">
          <rect x="690" y="44" width="550" height="456" rx="18" fill="#fff" :stroke="C.grayLight" stroke-width="2" />
          <text x="714" y="78" font-size="20" font-weight="700" class="t-ink">Inside the agent: its actual estimates</text>
          <text x="714" y="102" font-size="15">Demo patient {{ EX.patient }} · Bayesian LexTD3 · seed {{ EX.seed }} · Hansson 2010 · noisy labs</text>
          <g v-for="(v, k) in SHOWN" :key="k" :transform="`translate(${714 + k * 172},118)`">
            <rect :class="`chip-${k}`" x="0" y="0" width="160" height="50" rx="10" :fill="C.grayLight" />
            <text :class="`chipt-${k}`" x="12" y="22" font-size="17" font-weight="700" :fill="C.ink">Day {{ v.day }}</text>
            <text :class="`chipt-${k}`" x="12" y="41" font-size="12.5" :fill="C.ink">{{ VISIT_TEXT[k] }}</text>
          </g>
          <text x="714" y="232" font-size="54" font-weight="700" class="num" :fill="C.red">{{ pText }}</text>
          <text x="850" y="200" font-size="15.5" class="t-ink">estimated chance this patient would stay within</text>
          <text x="850" y="220" font-size="15.5" class="t-ink">the 10-day budget at full dose (100 mg/m² every visit)</text>
          <!-- predicted severe days at the reference doses -->
          <text x="714" y="262" font-size="15.5" font-weight="700" class="t-ink">Predicted severe days in the next course</text>
          <line :x1="BX(10)" :x2="BX(106)" :y1="BY(0)" :y2="BY(0)" :stroke="C.ink2" stroke-width="1.5" />
          <g v-for="(d, i) in EX.visits[0].ref_doses" :key="d">
            <rect :x="BX(d) - 22" :y="BY(sev[i])" width="44" :height="Math.max(1, BY(0) - BY(sev[i]))" rx="3" :fill="C.gray" />
            <text :x="BX(d)" :y="BY(sev[i]) - 7" text-anchor="middle" font-size="16" class="t-ink num">{{ sev[i].toFixed(1) }}</text>
            <text :x="BX(d)" :y="BY(0) + 20" text-anchor="middle" font-size="15">{{ d }}</text>
          </g>
          <text :x="BX(106)" :y="BY(0) + 40" text-anchor="end" font-size="14">reference dose, mg/m²</text>
          <line :x1="BX(b.dose)" :x2="BX(b.dose)" :y1="BY(0)" y2="282" :stroke="C.red" stroke-width="3" />
          <text :x="BX(b.dose) + (b.dose > 60 ? -8 : 8)" y="296" :text-anchor="b.dose > 60 ? 'end' : 'start'" font-size="15" font-weight="700" :fill="C.redDark" class="halo">dose given: {{ Math.round(b.dose) }} mg/m²</text>
          <g class="truth">
            <text x="714" y="466" font-size="15" class="t-ink" font-weight="700">In the simulation, P02 really is susceptible:</text>
            <text x="714" y="486" font-size="15" class="t-ink">{{ P02.ref_dsn_days }} severe days on the fixed full-dose schedule.</text>
          </g>
        </g>
      </svg>
      <div class="foot-a">Each estimate uses only measurements available at that visit (3 of {{ EX.visits.length }} visits shown). Probabilities, not certainty: the true parameters stay hidden.</div>
    </div>

    <!-- ================= scene B: lexicographic priority ================= -->
    <div class="sceneB">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <rect x="120" y="54" width="540" height="92" rx="16" fill="#fff" :stroke="C.ink" stroke-width="2.5" />
        <text x="390" y="92" text-anchor="middle" font-size="22" font-weight="700" class="t-ink">Is predicted toxicity above the budget?</text>
        <text x="390" y="122" text-anchor="middle" font-size="16">severe days so far + expected severe days ahead, vs 10 days</text>
        <Arrow :x1="300" :y1="148" :x2="220" :y2="210" :bend="8" />
        <Arrow :x1="480" :y1="148" :x2="560" :y2="210" :bend="-8" />
        <text x="236" y="186" text-anchor="end" font-size="18" font-weight="700" :fill="C.redDark">Yes</text>
        <text x="546" y="186" font-size="18" font-weight="700" class="t-ink">No</text>
        <rect class="box-yes" x="80" y="214" width="290" height="88" rx="16" :fill="C.redLight" :stroke="C.red" stroke-width="2.5" />
        <text x="225" y="252" text-anchor="middle" font-size="22" font-weight="700" :fill="C.redDark">Reduce toxicity first</text>
        <text x="225" y="280" text-anchor="middle" font-size="15" class="t-ink">push predicted severe days down</text>
        <rect class="box-no" x="410" y="214" width="290" height="88" rx="16" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
        <text x="555" y="252" text-anchor="middle" font-size="22" font-weight="700" class="t-ink">Improve tumor control</text>
        <text x="555" y="280" text-anchor="middle" font-size="15" class="t-ink">within the budget</text>
        <!-- gauge with two example situations -->
        <text x="150" y="474" font-size="15" class="t-ink" font-weight="700">Two example situations during training</text>
        <rect :x="GX(0)" y="392" :width="GX(20) - GX(0)" height="16" rx="8" :fill="C.grayLight" />
        <rect :x="GX(10)" y="392" :width="GX(20) - GX(10)" height="16" rx="0" :fill="C.redLight" />
        <line :x1="GX(10)" :x2="GX(10)" y1="380" y2="420" :stroke="C.red" stroke-width="3" />
        <text :x="GX(10)" y="440" text-anchor="middle" font-size="14" :fill="C.redDark" font-weight="700">10-day budget</text>
        <text :x="GX(0)" y="440" font-size="14">0 days</text>
        <text :x="GX(20)" y="440" text-anchor="end" font-size="14">20</text>
        <g class="mk-a"><path :d="`M${GX(13)},388 l-9,-14 h18 Z`" :fill="C.red" /><text :x="GX(13)" y="368" text-anchor="middle" font-size="14" :fill="C.redDark" font-weight="700">13 predicted</text></g>
        <g class="mk-b"><path :d="`M${GX(6)},388 l-9,-14 h18 Z`" :fill="C.ink2" /><text :x="GX(6)" y="368" text-anchor="middle" font-size="14" class="t-ink" font-weight="700">6 predicted</text></g>
        <path class="link-a" :d="`M${GX(13)},360 C${GX(13)},330 240,330 230,306`" fill="none" :stroke="C.red" stroke-width="2" stroke-dasharray="4 4" />
        <path class="link-b" :d="`M${GX(6)},352 C${GX(6)},330 520,330 540,306`" fill="none" :stroke="C.ink2" stroke-width="2" stroke-dasharray="4 4" />
      </svg>
      <div class="notes-col">
        <div class="notes"><b>A priority order, not a fixed trade-off.</b> Toxicity comes first whenever it is predicted to exceed the budget. Otherwise, the agent works on tumor control.</div>
        <div class="notes"><b>Used while training the policy.</b> It shapes how the policy learns. It is not a hard-coded rule at each treatment visit, and it cannot guarantee safety.</div>
        <div class="notes"><b>The 10 days are a research budget,</b> not an established clinical limit.</div>
      </div>
    </div>

    <!-- ================= scene C: the architecture ================= -->
    <div class="sceneC">
      <svg class="stage-svg" viewBox="0 0 1280 552" width="1280" height="552">
        <g class="flow">
          <Arrow :x1="262" :y1="170" :x2="300" :y2="170" :drawable="true" :head="12" />
          <Arrow :x1="532" :y1="170" :x2="570" :y2="170" :drawable="true" :head="12" />
          <Arrow :x1="802" :y1="170" :x2="840" :y2="170" :drawable="true" :head="12" />
          <Arrow :x1="1032" :y1="170" :x2="1070" :y2="170" :drawable="true" :head="12" :color="C.gold" />
        </g>
        <g class="node">
          <rect x="40" y="96" width="222" height="148" rx="16" fill="#fff" :stroke="C.ink2" stroke-width="2.5" />
          <Icons kind="blood" :x="92" :y="140" :s="0.75" /><Icons kind="scan" :x="150" :y="140" :s="0.75" /><Icons kind="doses" :x="208" :y="140" :s="0.75" />
          <text x="151" y="200" text-anchor="middle" font-size="19" font-weight="700" class="t-ink">Patient</text>
          <text x="151" y="224" text-anchor="middle" font-size="19" font-weight="700" class="t-ink">observations</text>
        </g>
        <g class="node">
          <rect x="300" y="96" width="232" height="148" rx="16" :fill="C.redLight" :stroke="C.red" stroke-width="2.5" />
          <text x="416" y="138" text-anchor="middle" font-size="19" font-weight="700" :fill="C.redDark">Bayesian belief</text>
          <text x="416" y="162" text-anchor="middle" font-size="19" font-weight="700" :fill="C.redDark">tracker</text>
          <text x="416" y="194" text-anchor="middle" font-size="15" class="t-ink">estimates how this</text>
          <text x="416" y="214" text-anchor="middle" font-size="15" class="t-ink">patient responds</text>
        </g>
        <g class="node">
          <rect x="570" y="96" width="232" height="148" rx="16" :fill="C.redLight" :stroke="C.red" stroke-width="2.5" />
          <text x="686" y="138" text-anchor="middle" font-size="19" font-weight="700" :fill="C.redDark">Learned dosing</text>
          <text x="686" y="162" text-anchor="middle" font-size="19" font-weight="700" :fill="C.redDark">policy</text>
          <text x="686" y="194" text-anchor="middle" font-size="15" class="t-ink">trained toxicity-first</text>
          <text x="686" y="214" text-anchor="middle" font-size="15" class="t-ink">(lexicographic TD3)</text>
        </g>
        <g class="node">
          <rect x="840" y="96" width="192" height="148" rx="16" :fill="C.goldLight" :stroke="C.gold" stroke-width="2.5" />
          <text x="936" y="146" text-anchor="middle" font-size="19" font-weight="700" class="t-ink">Proposed</text>
          <text x="936" y="170" text-anchor="middle" font-size="19" font-weight="700" class="t-ink">dose</text>
          <text x="936" y="200" text-anchor="middle" font-size="13.5" class="t-ink">withheld by protocol if</text>
          <text x="936" y="218" text-anchor="middle" font-size="13.5" class="t-ink">measured count &lt; {{ TRAIN.hold_threshold_anc }}</text>
        </g>
        <g class="node">
          <PatientFigure :x="1160" :y="96" :s="0.38" :seed="7" />
          <text x="1160" y="264" text-anchor="middle" font-size="17" font-weight="700" class="t-ink">Virtual patient</text>
        </g>
        <g class="ret">
          <path d="M1160,276 C1160,330 1100,330 1040,330 L262,330 C200,330 151,320 151,252" fill="none" :stroke="C.ink2" stroke-width="2.5" stroke-dasharray="7 6" />
          <path d="M151,246 l-7,13 h14 Z" :fill="C.ink2" />
          <text x="660" y="320" text-anchor="middle" font-size="15">new measurements at the next visit</text>
        </g>
        <g class="name">
          <text x="640" y="410" text-anchor="middle" font-size="48" font-weight="700" :fill="C.red">Bayesian Lexicographic TD3</text>
          <text x="640" y="444" text-anchor="middle" font-size="19" class="t-ink">Bayesian LexTD3 for short: our final architecture</text>
        </g>
      </svg>
      <div class="specs">{{ TRAIN.base_features }} measured features + {{ TRAIN.belief_features }} belief features = {{ TRAIN.policy_inputs }} policy inputs · population prior of {{ int(TRAIN.prior_particles) }} particles · continuous dose</div>
    </div>
  </div>
</template>

<style scoped>
.s5 { position: absolute; inset: 0; }
.sceneA, .sceneB, .sceneC { position: absolute; inset: 0; }
.stage-svg { position: absolute; left: 0; top: 0; overflow: visible; }
.pills { position: absolute; left: 56px; top: 0; display: flex; gap: 10px; z-index: 3; }
.pill { font-size: 15px; font-weight: 700; padding: 5px 12px; border-radius: 14px; background: var(--gray-light); color: var(--ink2); }
.pill.on { background: var(--red); color: #fff; }
.pill-wrap { position: relative; display: inline-block; }
.pill-2 { position: absolute; left: 0; top: 0; white-space: nowrap; }
.foot-a { position: absolute; left: 112px; top: 512px; width: 1128px; font-size: 15px; color: var(--ink2); }
.notes-col { position: absolute; left: 760px; top: 54px; width: 470px; display: flex; flex-direction: column; gap: 22px; }
.notes { font-size: 19px; line-height: 1.35; color: var(--ink); border-left: 4px solid var(--gray-light); padding-left: 14px; }
.notes b { color: var(--ink); }
.specs { position: absolute; left: 0; right: 0; top: 480px; text-align: center; font-size: 17px; color: var(--ink2); }
</style>
